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

    def build_augmented_prompts(target_df, neighbor_indices, neighbor_distances, reference_df, skip_k=0, threshold=0.95):
            prompts = []
            for row_idx, row in target_df.iterrows():
                indices = neighbor_indices[row_idx]
                distances = neighbor_distances[row_idx]
                
                # Convert cosine distance to similarity (1 - dist)
                similarities = 1 - distances
                
                valid_indices = []
                # Start loop from skip_k to bypass the "top k" matches
                for i in range(skip_k, len(indices)):
                    # Only keep neighbors that aren't 'twins' (below threshold)
                    if similarities[i] < threshold:
                        valid_indices.append(indices[i])
                    
                    # Stop once we have 3 good examples
                    if len(valid_indices) == 3:
                        break
                
                similar_text = format_similar_examples(valid_indices, reference_df)
                prompt = (
                    f"Target Headline: '{row['headline']}'\n"
                    f"Calculated Incongruity Score: {row['incongruity_score']:.4f}\n\n"
                    f"Similar Past Examples:\n{similar_text}\n"
                    f"Determine if the Target Headline is sarcastic. (1 for yes, 0 for no)"
                )
                prompts.append(prompt)
            return prompts

    train_df['augmented_prompt'] = build_augmented_prompts(
        train_df, train_indices, train_distances, train_df, 
        skip_k=1, threshold=0.95
    )
    test_df['augmented_prompt'] = build_augmented_prompts(
        test_df, test_indices, test_distances, train_df, 
        skip_k=0, threshold=0.95
    )

    train_df['labels'] = train_df['is_sarcastic']
    test_df['labels'] = test_df['is_sarcastic']

    # ---------------------------------------------------------
    # 4. Convert back to HuggingFace Dataset format
    # ---------------------------------------------------------
    train_dataset = Dataset.from_pandas(train_df[['augmented_prompt', 'labels']], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[['augmented_prompt', 'labels']], preserve_index=False)
    dataset = DatasetDict({"train": train_dataset, "test": test_dataset})

    print("Sample Train Prompt:\n")
    print(dataset["train"][0]['augmented_prompt'])
    print("-" * 50)

    print("Train items:", len(dataset["train"]))
    print("Test items:", len(dataset["test"]))

    # -------------------------
    # 5. Define model and tokenizer
    # -------------------------
    model_name = "Qwen/Qwen3.5-9B"
    print(f"Loading tokenizer and model: {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token  

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    
    print("Loaded model")

    # -------------------------
    # 6. Apply PEFT / LoRA config
    # -------------------------
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=16,
        lora_dropout=0.01,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # -------------------------
    # 7. Tokenize Dataset
    # -------------------------
    def tokenize(batch):
        return tokenizer(
            batch["augmented_prompt"],
            truncation=True,
            padding="max_length",
            max_length=512 
        )

    print("Tokenizing dataset...")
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
    # 9. Train Model
    # -------------------------
    checkpoint_dir = "./qwen_sarcasm_checkpoints" # Changed to local path
    os.makedirs(checkpoint_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=checkpoint_dir,
        per_device_train_batch_size=8, 
        gradient_accumulation_steps=4, 
        per_device_eval_batch_size=4,  
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_steps=1000,
        save_strategy="epoch",
        eval_strategy="epoch", # Depending on transformers version, this might need to be evaluation_strategy="epoch"
        save_total_limit=3,
        dataloader_pin_memory=True,
        dataloader_num_workers=4, # Raised slightly since server environments have more cores
        load_best_model_at_end=True,
        report_to="none",
        gradient_checkpointing=True, 
        # H100 Optimization: H100 natively supports bf16 really well. We enable bf16 to prevent fp16 scaling crashes
        bf16=True, 
        fp16=False,
        optim="paged_adamw_8bit", 
        max_grad_norm=0.3,
        warmup_ratio=0.03,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    print("Training complete. Saving final model weights...")
    trainer.save_model(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    print("Model and tokenizer saved successfully!")

if __name__ == "__main__":
    main()
