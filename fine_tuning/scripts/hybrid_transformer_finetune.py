import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset as PyTorchDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from tqdm import tqdm

RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_NAME = "bert-base-uncased"

# Auxiliary multitask loss weights
ALPHA_W2V = 0.01
ALPHA_SENT = 0.005

# =====================================================
# Step 1: Define Hybrid Model with Context Incongruity
# =====================================================
class HybridSarcasmClassifier(nn.Module):
    def __init__(
        self,
        transformer_model=MODEL_NAME,
        nn_type="dense",
        multitask=False,
        w2v_dim=None,
        sent_dim=None,
    ):
        super(HybridSarcasmClassifier, self).__init__()
        self.transformer = AutoModel.from_pretrained(transformer_model)
        hidden_size = self.transformer.config.hidden_size

        self.nn_type = nn_type
        self.multitask = multitask

        # ================================
        # Feature Extractors
        # ================================
        if nn_type == "simple":
            input_size = hidden_size + 1  # + incongruity

            layers = [] # 2 MLP layers
            layers.append(nn.Linear(input_size, 512))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            
            layers.append(nn.Linear(512, 512))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            self.feature_extractor = nn.Sequential(*layers)

            feature_output_size = 512
        
        
        elif nn_type == "dense":
            input_size = hidden_size + 1  # + incongruity

            layers = []
            layers.append(nn.Linear(input_size, 512))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            
            for i in range(9):  # 10 MLP layers
                layers.append(nn.Linear(512, 512))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.2))
            self.feature_extractor = nn.Sequential(*layers)

            feature_output_size = 512

        elif nn_type == "lstm":
            self.lstm = nn.LSTM(hidden_size, 128, batch_first=True, bidirectional=True)
            feature_output_size = 256 + 1  # + incongruity

        elif nn_type == "cnn":
            self.conv = nn.Conv1d(hidden_size, 128, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveMaxPool1d(1)
            feature_output_size = 128 + 1  # + incongruity

        else:
            raise ValueError("nn_type must be one of ['dense','lstm','cnn']")

        # ================================
        # Shared Classifier (SAME for all)
        # ================================
        self.classifier = nn.Sequential(
            nn.Linear(feature_output_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

        if self.multitask:
            if w2v_dim is None or sent_dim is None:
                raise ValueError("w2v_dim and sent_dim are required when multitask=True")
            self.w2v_head = nn.Linear(feature_output_size, w2v_dim)
            self.sent_head = nn.Linear(feature_output_size, sent_dim)

    def forward(self, input_ids, attention_mask, incongruity=None):
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        last_hidden_state = transformer_outputs.last_hidden_state
        
        # ================================
        # Simple (MLP)
        # ================================
        if self.nn_type == "simple":
            x = last_hidden_state[:, 0, :]  # CLS

            if incongruity is not None:
                incongruity = incongruity.unsqueeze(1)
                x = torch.cat((x, incongruity), dim=1)

            x = self.feature_extractor(x)

        # ================================
        # Dense (MLP)
        # ================================
        if self.nn_type == "dense":
            x = last_hidden_state[:, 0, :]  # CLS
            if incongruity is not None:
                incongruity = incongruity.unsqueeze(1)
                x = torch.cat((x, incongruity), dim=1)

            x = self.feature_extractor(x)

        # ================================
        # LSTM
        # ================================
        elif self.nn_type == "lstm":
            lstm_out, _ = self.lstm(last_hidden_state)
            x = torch.mean(lstm_out, dim=1)

            if incongruity is not None:
                incongruity = incongruity.unsqueeze(1)
                x = torch.cat((x, incongruity), dim=1)

        # ================================
        # CNN
        # ================================
        elif self.nn_type == "cnn":
            x = last_hidden_state.permute(0, 2, 1)
            x = self.conv(x)
            x = self.pool(x).squeeze(-1)

            if incongruity is not None:
                incongruity = incongruity.unsqueeze(1)
                x = torch.cat((x, incongruity), dim=1)

        # ================================
        # Shared classifier
        # ================================
        logits = self.classifier(x)

        if self.multitask:
            pred_w2v = self.w2v_head(x)
            pred_sent = self.sent_head(x)
            return {
                "logits": logits,
                "pred_w2v": pred_w2v,
                "pred_sent": pred_sent,
            }

        return {
            "logits": logits,
        }

# =====================================================
# Step 2: Define PyTorch Dataset
# =====================================================
class SarcasmDataset(PyTorchDataset):
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = {
            'input_ids': torch.tensor(self.dataset[idx]['input_ids']),
            'attention_mask': torch.tensor(self.dataset[idx]['attention_mask']),
            'incongruity': torch.tensor(self.dataset[idx]['incongruity'], dtype=torch.float)
        }
        item['labels'] = torch.tensor(self.dataset[idx]['is_sarcastic'])
        if 'w2v' in self.dataset[idx]:
            item['w2v'] = torch.tensor(self.dataset[idx]['w2v'], dtype=torch.float)
        if 'sent' in self.dataset[idx]:
            item['sent'] = torch.tensor(self.dataset[idx]['sent'], dtype=torch.float)
        return item

# =====================================================
# Step 3: Main Training Script
# =====================================================
def main():
    # GPU Setup
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected! This script requires CUDA.")
    device = torch.device('cuda')
    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")

    # Load CSV
    df = pd.read_csv('preprocessed_data.csv')
    print(f"Loaded {len(df)} samples")

    w2v_path = 'word2vec_embeddings.npy'
    sent_path = 'sentence_transformer_embeddings.npy'
    if not os.path.exists(w2v_path) or not os.path.exists(sent_path):
        raise FileNotFoundError(
            "Multitask mode requires both word2vec_embeddings.npy and "
            "sentence_transformer_embeddings.npy in the current working directory."
        )

    w2v_all = np.load(w2v_path).astype(np.float32)
    sent_all = np.load(sent_path).astype(np.float32)
    if len(w2v_all) != len(df) or len(sent_all) != len(df):
        raise ValueError("Embedding arrays must have the same length as preprocessed_data.csv")
    print("Multitask mode ON: auxiliary embedding regression heads enabled.")

    texts_all = df['headline'].astype(str)
    y_all = df['is_sarcastic'].astype(int).values

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    def tokenize(batch):
        return tokenizer(batch['headline'], padding='max_length', truncation=True, max_length=64)

    # Tokenize
    tokenized_data = tokenize({'headline': df['headline'].tolist()})

    incongruity_scores = df['incongruity_score'].astype(float).tolist()

    # Build dataset
    dataset = []
    for i in range(len(df)):
        row = {
            'input_ids': tokenized_data['input_ids'][i],
            'attention_mask': tokenized_data['attention_mask'][i],
            'is_sarcastic': df['is_sarcastic'][i],
            'incongruity': incongruity_scores[i]
        }
        row['w2v'] = w2v_all[i]
        row['sent'] = sent_all[i]
        dataset.append(row)

    # Split Train / Test (stratified)
    indices = np.arange(len(y_all))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )

    train_texts = texts_all.iloc[train_idx].tolist()
    test_texts = texts_all.iloc[test_idx].tolist()
    y_train_dl = y_all[train_idx]
    y_test_dl = y_all[test_idx]

    # Build split datasets from selected indices
    train_data = [dataset[i] for i in train_idx]
    test_data = [dataset[i] for i in test_idx]

    # DataLoaders
    train_loader = DataLoader(SarcasmDataset(train_data), batch_size=32, shuffle=True)
    test_loader = DataLoader(SarcasmDataset(test_data), batch_size=64)

    # Model
    w2v_dim = w2v_all.shape[1]
    sent_dim = sent_all.shape[1]
    model = HybridSarcasmClassifier(
        transformer_model=MODEL_NAME,
        nn_type="simple",
        multitask=True,
        w2v_dim=w2v_dim,
        sent_dim=sent_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    criterion = nn.CrossEntropyLoss()
    aux_mse = nn.MSELoss()
    epochs = 5
    total_steps = len(train_loader)*epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1*total_steps), num_training_steps=total_steps)

    # Training loop
    print("\nStarting training...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} Training"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            incongruity = batch['incongruity'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, incongruity=incongruity)
            logits = outputs['logits']
            loss = criterion(logits, labels)

            target_w2v = batch['w2v'].to(device)
            target_sent = batch['sent'].to(device)
            l_w2v = aux_mse(outputs['pred_w2v'], target_w2v)
            l_sent = aux_mse(outputs['pred_sent'], target_sent)
            loss = loss + ALPHA_W2V * l_w2v + ALPHA_SENT * l_sent

            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.detach().cpu().numpy())
            train_labels.extend(labels.detach().cpu().numpy())
        avg_train_loss = train_loss / len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        train_precision = precision_score(train_labels, train_preds, average='macro', zero_division=0)
        train_recall = recall_score(train_labels, train_preds, average='macro', zero_division=0)
        train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)

        print(
            f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f} "
            f"| Train Precision: {train_precision:.4f} | Train Recall: {train_recall:.4f} | Train F1: {train_f1:.4f}"
        )

    # Evaluate on test set after final epoch
    print("\nEvaluating on test set...")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            incongruity = batch['incongruity'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, incongruity=incongruity)
            preds = torch.argmax(outputs['logits'], dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Compute metrics
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    print("\nFinal Test Metrics:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report (per class):")
    print(classification_report(all_labels, all_preds, digits=4))

if __name__ == "__main__":
    main()
