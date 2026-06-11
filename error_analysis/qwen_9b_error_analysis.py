import os
import json
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

def main():
    # ---------------------------------------------------------
    # 0. Check GPU Availability
    # ---------------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected! This script is strictly meant to be run with an NVIDIA H100 (or equivalent GPU). Check your slurm job configuration.")
    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")

    # ---------------------------------------------------------
    # 1. Load Dataset, Embeddings, and Features
    # ---------------------------------------------------------
    # Updated paths to point to the local workspace
    csv_path = 'preprocessed_data.csv'
    embeddings_path = 'sentence_transformer_embeddings.npy'

    print("Loading data...")
    df = pd.read_csv(csv_path)
    embeddings = np.load(embeddings_path)

    print("Splitting dataset into train/test...")
    train_df, test_df, train_embeddings, test_embeddings = train_test_split(
        df,
        embeddings,
        test_size=0.2,
        random_state=42,
        stratify=df['is_sarcastic']
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # ---------------------------------------------------------
    # 2. Find Nearest Neighbors for RAG (Top 3 similar)
    # ---------------------------------------------------------
    print("Computing nearest neighbors on training set...")
    nn = NearestNeighbors(n_neighbors=4, metric='cosine') # 4 to include itself for train rows
    nn.fit(train_embeddings)
    train_distances, train_indices = nn.kneighbors(train_embeddings)
    test_distances, test_indices = nn.kneighbors(test_embeddings)

    # ---------------------------------------------------------
    # 3. Augment Prompts with RAG & Features
    # ---------------------------------------------------------
    def format_similar_examples(similar_indices, reference_df):
        similar_text = ""
        for idx in similar_indices:
            sim_row = reference_df.iloc[idx]
            similar_text += f"- '{sim_row['headline']}' (Label: {sim_row['is_sarcastic']})\n"
        return similar_text

    def build_augmented_prompts(target_df, neighbor_indices, reference_df, skip_self=False):
        prompts = []
        for row_idx, row in target_df.iterrows():
            similar_indices = neighbor_indices[row_idx]
            similar_indices = similar_indices[1:4] if skip_self else similar_indices[:3]
            similar_text = format_similar_examples(similar_indices, reference_df)
            prompt = (
                f"Target Headline: '{row['headline']}'\n"
                f"Calculated Incongruity Score: {row['incongruity_score']:.4f}\n\n"
                # f"Similar Examples:\n{similar_text}\n"
                f"Determine if the Target Headline is sarcastic. (1 for yes, 0 for no)"
            )
            prompts.append(prompt)
        return prompts

    train_df['augmented_prompt'] = build_augmented_prompts(
        train_df, train_indices, train_df, skip_self=True
    )
    test_df['augmented_prompt'] = build_augmented_prompts(
        test_df, test_indices, train_df, skip_self=False
    )

    train_df['labels'] = train_df['is_sarcastic']
    test_df['labels'] = test_df['is_sarcastic']

    # ---------------------------------------------------------
    # 4. Convert back to HuggingFace Dataset format
    # ---------------------------------------------------------
    train_dataset = Dataset.from_pandas(train_df[['augmented_prompt', 'incongruity_score', 'labels']], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[['augmented_prompt', 'incongruity_score', 'labels']], preserve_index=False)
    dataset = DatasetDict({"train": train_dataset, "test": test_dataset})

    print("Sample Train Prompt:\n")
    print(dataset["train"][0]['augmented_prompt'])
    print("-" * 50)

    print("Train items:", len(dataset["train"]))
    print("Test items:", len(dataset["test"]))

    # -------------------------
    # 5. Load base model + fine-tuned checkpoint from Hugging Face
    # -------------------------

    base_model_name = "Qwen/Qwen3.5-9B"
    repo_id = "Gilbb/CS4248-Qwen-3.5-9B-wFeatures"
    checkpoint_subfolder = "qwen_sarcasm_checkpoints/checkpoint-2148"

    print(f"Loading tokenizer from base model: {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token  

    print(f"Loading base model: {base_model_name}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=2,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    print(f"Loading fine-tuned LoRA checkpoint: {repo_id}/{checkpoint_subfolder}...")
    model = PeftModel.from_pretrained(
        model,
        repo_id,
        subfolder=checkpoint_subfolder,
        is_trainable=False,
    )
    model.eval()
    print("Loaded fine-tuned checkpoint")

    # -------------------------
    # 6. Tokenize Dataset
    # -------------------------
    def tokenize(batch):
        return tokenizer(
            batch["augmented_prompt"],
            truncation=True,
            padding="max_length",
            max_length=512 
        )

    print("Tokenizing dataset...")
    test_df = dataset["test"].to_pandas().reset_index(drop=True)
    tokenized = dataset.map(tokenize, batched=True)
    tokenized = tokenized.remove_columns(["augmented_prompt"])

    # -------------------------
    # 8. Define Metrics
    # -------------------------
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "precision": precision_score(labels, preds),
            "recall": recall_score(labels, preds),
            "f1": f1_score(labels, preds),
        }

    # -------------------------
    # 8. Evaluate loaded model and print error analysis
    # -------------------------
    checkpoint_dir = "./qwen_sarcasm_error_analysis_results"
    os.makedirs(checkpoint_dir, exist_ok=True)

    trainer = Trainer(
        model=model,
        train_dataset=None,
        eval_dataset=tokenized["test"],
        compute_metrics=compute_metrics,
    )

    print("Running evaluation on test set...")
    predictions_output = trainer.predict(tokenized["test"])
    metrics = compute_metrics((predictions_output.predictions, predictions_output.label_ids))
    print("Evaluation metrics:", metrics)

    predicted_labels = np.argmax(predictions_output.predictions, axis=1)
    actual_labels = predictions_output.label_ids

    def classify_outcome(actual, predicted):
        if actual == 1 and predicted == 1:
            return "TP"
        if actual == 0 and predicted == 0:
            return "TN"
        if actual == 0 and predicted == 1:
            return "FP"
        return "FN"

    print("\nprompt incongruity_score actual classified classification")
    for i, predicted in enumerate(predicted_labels):
        prompt_one_line = str(test_df.loc[i, "augmented_prompt"]).replace("\n", " ").strip()
        incongruity_score = float(test_df.loc[i, "incongruity_score"])
        actual = int(actual_labels[i])
        classified = int(predicted)
        classification = classify_outcome(actual, classified)
        print(f"{prompt_one_line} {incongruity_score:.4f} {actual} {classified} {classification}")

if __name__ == "__main__":
    main()
