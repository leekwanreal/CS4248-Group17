import os
import json
import numpy as np
import pandas as pd
import dill as pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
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

    print("Training Naive Bayes...")
    nb_model = MultinomialNB(alpha=1.0)
    nb_model.fit(X_train_vec, y_train)

    print("Evaluating model...")
    y_pred_nb = nb_model.predict(X_test_vec)
    nb_accuracy = accuracy_score(y_test, y_pred_nb)
    nb_f1 = f1_score(y_test, y_pred_nb, average='weighted', zero_division=0)

    print(f'Naive Bayes Accuracy: {nb_accuracy:.4f}')
    print(f'Naive Bayes F1 (weighted): {nb_f1:.4f}')

    # Save model and metrics locally
    checkpoint_dir = './naive_bayes_checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    with open(os.path.join(checkpoint_dir, 'model.pkl'), 'wb') as f:
        pickle.dump({
            'model': nb_model,
            'feature_pipeline': vectorizer
        }, f)

    with open(os.path.join(checkpoint_dir, 'metrics.json'), 'w') as f:
        json.dump({
            'accuracy': float(nb_accuracy),
            'f1_weighted': float(nb_f1)
        }, f, indent=2)
        
    print(f"Model and metrics saved successfully to {checkpoint_dir}!")

if __name__ == "__main__":
    main()