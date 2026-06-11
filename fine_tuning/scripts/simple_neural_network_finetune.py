import os
import json
import numpy as np
import pandas as pd
import dill as pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

def main():
    print("Loading data...")
    csv_path = 'preprocessed_data.csv'
    df = pd.read_csv(csv_path)

    # Assume text is in 'headline' and label is in 'is_sarcastic'
    texts = df['headline'].astype(str)
    labels = df['is_sarcastic'].astype(int)

    RANDOM_STATE = 42
    TEST_SIZE = 0.2

    print("Splitting data...")
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )
    
    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)

    print("Training Simple Neural Network (SVD + MLP)...")
    snn_model = Pipeline([
        ('svd', TruncatedSVD(n_components=300, random_state=RANDOM_STATE)),
        ('mlp', MLPClassifier(
            hidden_layer_sizes=(128,),
            activation='relu',
            solver='adam',
            alpha=1e-4,
            batch_size=128,
            learning_rate_init=1e-3,
            max_iter=20,
            early_stopping=True,
            random_state=RANDOM_STATE
        ))
    ])

    snn_model.fit(X_train_vec, y_train)

    print("Evaluating model...")
    y_pred_snn = snn_model.predict(X_test_vec)
    snn_accuracy = accuracy_score(y_test, y_pred_snn)
    snn_f1 = f1_score(y_test, y_pred_snn, average='weighted', zero_division=0)

    print(f'Simple Neural Network Accuracy: {snn_accuracy:.4f}')
    print(f'Simple Neural Network F1 (weighted): {snn_f1:.4f}')

    # Save model and metrics locally
    checkpoint_dir = './simple_neural_network_checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    with open(os.path.join(checkpoint_dir, 'model.pkl'), 'wb') as f:
        pickle.dump({
            'model': snn_model,
            'feature_pipeline': vectorizer
        }, f)

    with open(os.path.join(checkpoint_dir, 'metrics.json'), 'w') as f:
        json.dump({
            'accuracy': float(snn_accuracy),
            'f1_weighted': float(snn_f1)
        }, f, indent=2)

    print(f"Model and metrics saved successfully to {checkpoint_dir}!")

if __name__ == "__main__":
    main()