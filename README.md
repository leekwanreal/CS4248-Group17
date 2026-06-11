# CS4248 Sarcasm Detection on News Headlines



A comprehensive Natural Language Processing (NLP) pipeline developed for **CS4248: Natural Language Processing** at the **National University of Singapore (NUS)**. This repository contains the source code, experimental setups, and evaluation pipelines for detecting sarcasm in short-form text content, specifically benchmarking traditional models against customized hybrid transformer architectures and fine-tuned Large Language Models (LLMs).

For a complete breakdown of our architectural choices, structural limitations, and semantic diagnostics, please refer to the comprehensive file included in this repository: **`CS4248_Group_17_Report.pdf`**.

---

## 🚀 Key Contributions

* **Semantic Incongruity Feature Engineering:** Designed an explicit text representation feature utilizing TextBlob word-level polarity boundaries to calculate intra-headline sentiment contrast.


* **Retrieval-Augmented Classification:** Implemented an in-context learning framework using `all-MiniLM-L6-v2` dense vectors to pass the top $k=3$ most semantically relevant training examples directly into LLM prompt templates.


* **Multitask Representation Alignment:** Extended baseline transformer objectives by mapping classification layers to auxiliary semantic spaces (Word2Vec and Sentence Transformers), optimizing learned embeddings beyond plain classification boundaries.



---

## 📊 Performance Benchmark

All architectures were evaluated using a stratified $80/20$ train-test split under fixed seed environments to guarantee strict baseline reproducibility. Performance metrics are measured via standard F1-scores alongside metric classifications.

| Model Category | Architecture / Model Variant | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Models** | Naive Bayes ($\alpha=1.0$) | 0.7989 | 0.7974 | 0.7989 | 0.7982 |
| | Logistic Regression ($L_2$) | 0.7923 | 0.7916 | 0.7923 | 0.7916 |
| | Simple NN (Truncated SVD + MLP) | 0.7390 | 0.7395 | 0.7390 | 0.7385 |
| | BERT Multitask Model | 0.9212 | 0.9221 | 0.9212 | 0.9211 |
| **Hybrid Models** | BERT + Shallow NN | 0.9256 | 0.9277 | 0.9241 | 0.9252 |
| | BERT + Deep NN (10 Layers) | 0.9271 | 0.9286 | 0.9259 | 0.9268 |
| | **BERT + LSTM** | **0.9292** | **0.9318** | **0.9276** | **0.9288** |
| | BERT + CNN (1D Feature Map) | 0.9258 | 0.9279 | 0.9242 | 0.9253 |
| **Large Language Models** | Qwen3.5 0.8B (LoRA) | 0.9296 | 0.9323 | 0.9190 | 0.9256 |
| | Qwen3.5 0.8B w/ Retrieval | 0.9322 | 0.9354 | 0.9225 | 0.9289 |
| | Qwen3.5 9B (LoRA) | 0.9627 | 0.9658 | 0.9618 | 0.9636 |
| | 🏆 **Qwen3.5 9B w/ Retrieval** | **0.9706** | **0.9692** | **0.9692** | **0.9692** |

(Note: Data leakage mitigations are integrated within the retrieval loop; self-matching items are skipped, and near-duplicate text templates with similarity markers over 0.95 are programmatically rejected.)

---

## 🛠️ Pipeline Setup & Core Methods

### 1. Preprocessing & Representation Options

* **Lexical Cleaning:** Handles manual contraction expansion, token-level lemmatization, stop-word removal, and maps key punctuations (e.g., `!` or `?`) to specific textual tokens (`exclamation_mark`, `question_mark`) to capture structural cues.


* **Sparse Vectors:** Implements a TF-IDF vectorizer mapping unigrams and bigrams up to a fixed limit of 20,000 top features.


* **Dense Encodings:** Generates 100-dimensional averaged token representations via Word2Vec alongside continuous 384-dimensional whole-headline semantic sentences via `all-MiniLM-L6-v2`.



### 2. Custom Multitask Loss Formulation

For structural models, auxiliary target heads optimize both lexical data and global embedding properties concurrently:


$$\mathcal{L} = \mathcal{L}_{\text{CE}} + 0.01\mathcal{L}_{\text{WMSE}} + 0.005\mathcal{L}_{\text{LMSE}}$$


This balance pushes encoders to build enriched multi-tiered decision configurations.

### 3. Parameter-Efficient LoRA Tuning

* **Target Layer Adjustments:** Injects rank adapter models across both attention heads and deep feed-forward structures (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).


* **Hyperparameters:** Configured with rank $r=16$, alpha $\alpha=16$, yielding 30 million tunable parameters (roughly 0.365% of the total 9B scale framework).


* **Memory Constraining:** Adapts 8-bit paged AdamW matrix execution, mixed-precision configurations (`bfloat16`), and activation gradient checkpointing to reduce hardware deployment pressure down to a single 40 GB storage footprint.



---

## 📂 Project Repository View

```text
├── CS4248_Group_17_Report.pdf  # Main project report file
├── data_preprocessing/         # Dataset processing caches & raw headline splits
├── error_analysis/             # Analysis of results
├── fine_tuning/
│   ├── batch/                  # Preprocessed dataset
│   ├── scripts/                # Python code for running 
├── requirements.txt            # System dependencies
└── README.md                   # Overview of project & instructions

```

---


## 📜 Academic Acknowledgements

We would like to express our gratitude to our mentor Ms. Esther Gan for her direction, along with Dr. Kan Min-Yen and Dr. Christian von der Weth for providing the theoretical foundational NLP frameworks that enabled this research.