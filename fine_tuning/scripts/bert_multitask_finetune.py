import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "bert-base-uncased"
RANDOM_STATE = 42
TEST_SIZE = 0.2
BATCH_SIZE = 16
MAX_LEN = 128
EPOCHS = 3

ENCODER_LR = 5e-6
HEAD_LR = 5e-5
WEIGHT_DECAY = 0.01
FREEZE_ENCODER_STEPS = 200

ALPHA_W2V = 0.01
ALPHA_SENT = 0.005

GRAD_CLIP_NORM = 1.0


class SarcasmDataset(Dataset):
    def __init__(self, texts, labels, w2v, sent, extra, score):
        self.texts = texts
        self.labels = labels
        self.w2v = w2v
        self.sent = sent
        self.extra = extra
        self.score = score

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "labels": int(self.labels[idx]),
            "w2v": self.w2v[idx],
            "sent": self.sent[idx],
            "extra": self.extra[idx],
            "score": float(self.score[idx]),
        }


class MultiTaskBert(nn.Module):
    def __init__(self, model_name, w2v_dim=1000, sent_dim=3840, num_labels=2, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(hidden, num_labels)
        self.w2v_head = nn.Linear(hidden, w2v_dim)
        self.sent_head = nn.Linear(hidden, sent_dim)

    def forward(self, input_ids, attention_mask, return_debug=False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0, :])
        cls = cls.to(self.cls_head.weight.dtype)
        logits = self.cls_head(cls)
        pred_w2v = self.w2v_head(cls)
        pred_sent = self.sent_head(cls)
        if return_debug:
            return logits, pred_w2v, pred_sent, cls
        return logits, pred_w2v, pred_sent


def cosine_diag(a, b, eps=1e-8):
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + eps)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return np.sum(a_norm * b_norm, axis=1)


def evaluate_multitask(model, dataloader, device):
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
            pred = torch.argmax(logits, dim=1)
            preds.extend(pred.cpu().numpy())
            golds.extend(labels.cpu().numpy())

    return {
        "accuracy": float(accuracy_score(golds, preds)),
        "precision": float(precision_score(golds, preds, average="weighted", zero_division=0)),
        "recall": float(recall_score(golds, preds, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(golds, preds, average="weighted", zero_division=0)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print("Loading data...")
    df = pd.read_csv('preprocessed_data.csv')
    w2v_all = np.load('word2vec_embeddings.npy').astype(np.float32)
    sent_all = np.load('sentence_transformer_embeddings.npy').astype(np.float32)

    texts_all = df['headline'].astype(str)
    y_all = df['is_sarcastic'].astype(int).values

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

    w2v_train = w2v_all[train_idx]
    w2v_test = w2v_all[test_idx]
    sent_train = sent_all[train_idx]
    sent_test = sent_all[test_idx]

    extra_train = np.concatenate([w2v_train, sent_train], axis=1).astype(np.float32)
    extra_test = np.concatenate([w2v_test, sent_test], axis=1).astype(np.float32)

    pca_score = PCA(n_components=min(100, sent_train.shape[1], w2v_train.shape[1]), random_state=RANDOM_STATE)
    sent_train_100 = pca_score.fit_transform(sent_train).astype(np.float32)
    sent_test_100 = pca_score.transform(sent_test).astype(np.float32)

    # Note: Need to make sure pca n_components matches w2v_train dimensions if we do cosine distance directly.
    # The original script assumes w2v has >= 100 or specifically matchable dimensions
    # We will adjust pca components to match w2v_train exactly to avoid cosine dimension errors.
    pca_comp = w2v_train.shape[1]
    pca_score = PCA(n_components=pca_comp, random_state=RANDOM_STATE)
    sent_train_score = pca_score.fit_transform(sent_train).astype(np.float32)
    sent_test_score = pca_score.transform(sent_test).astype(np.float32)

    score_train = cosine_diag(w2v_train, sent_train_score).astype(np.float32)
    score_test = cosine_diag(w2v_test, sent_test_score).astype(np.float32)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def collate_fn(batch):
        texts = [x["text"] for x in batch]
        enc = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        enc["w2v"] = torch.tensor(np.stack([x["w2v"] for x in batch]), dtype=torch.float32)
        enc["sent"] = torch.tensor(np.stack([x["sent"] for x in batch]), dtype=torch.float32)
        enc["extra"] = torch.tensor(np.stack([x["extra"] for x in batch]), dtype=torch.float32)
        enc["score"] = torch.tensor([x["score"] for x in batch], dtype=torch.float32)
        return enc

    train_ds = SarcasmDataset(train_texts, y_train_dl, w2v_train, sent_train, extra_train, score_train)
    test_ds = SarcasmDataset(test_texts, y_test_dl, w2v_test, sent_test, extra_test, score_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    print("Initializing model...")
    w2v_dim = w2v_train.shape[1]
    sent_dim = sent_train.shape[1]
    
    multitask_model = MultiTaskBert(MODEL_NAME, w2v_dim=w2v_dim, sent_dim=sent_dim).to(device)
    multitask_model = multitask_model.float()

    for p in multitask_model.encoder.parameters():
        p.requires_grad = False

    head_params = list(multitask_model.cls_head.parameters()) + list(multitask_model.w2v_head.parameters()) + list(multitask_model.sent_head.parameters())
    optimizer_mt = torch.optim.AdamW(
        [
            {"params": multitask_model.encoder.parameters(), "lr": ENCODER_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
        eps=1e-8,
    )
    loss_ce = nn.CrossEntropyLoss()
    loss_mse = nn.MSELoss()

    global_step = 0
    print("Starting training...")

    for epoch in range(EPOCHS):
        multitask_model.train()
        running_loss = 0.0
        valid_loss_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            global_step += 1

            if global_step == FREEZE_ENCODER_STEPS + 1:
                for p in multitask_model.encoder.parameters():
                    p.requires_grad = True
                print(f"Encoder unfrozen at global_step={global_step}")

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            target_w2v = batch["w2v"].to(device)
            target_sent = batch["sent"].to(device)

            logits, pred_w2v, pred_sent = multitask_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_debug=False,
            )

            l_cls = loss_ce(logits, labels)
            l_w2v = loss_mse(pred_w2v, target_w2v)
            l_sent = loss_mse(pred_sent, target_sent)
            loss = l_cls + ALPHA_W2V * l_w2v + ALPHA_SENT * l_sent

            optimizer_mt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(multitask_model.parameters(), GRAD_CLIP_NORM)
            optimizer_mt.step()

            running_loss += loss.item()
            valid_loss_steps += 1

        mt_metrics = evaluate_multitask(multitask_model, test_loader, device)
        epoch_loss = running_loss / max(valid_loss_steps, 1)
        print(
            f"[Multitask] Epoch {epoch + 1}/{EPOCHS} "
            f"loss={epoch_loss:.4f} "
            f"acc={mt_metrics['accuracy']:.4f} "
            f"precision={mt_metrics['precision']:.4f} "
            f"recall={mt_metrics['recall']:.4f} "
            f"f1={mt_metrics['f1_weighted']:.4f}"
        )

    final_metrics = evaluate_multitask(multitask_model, test_loader, device)
    print(
        "Final test metrics: "
        f"accuracy={final_metrics['accuracy']:.4f} "
        f"precision={final_metrics['precision']:.4f} "
        f"recall={final_metrics['recall']:.4f} "
        f"f1={final_metrics['f1_weighted']:.4f}"
    )

    print("Training complete. Saving final model weights...")
    checkpoint_dir = "./bert_multiclass_checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    torch.save(multitask_model.state_dict(), os.path.join(checkpoint_dir, "pytorch_model.bin"))
    tokenizer.save_pretrained(checkpoint_dir)
    print("Model and tokenizer saved successfully!")

if __name__ == "__main__":
    main()