# Summary
We used 2 approach for pre-processing: sparse vectors (TF-IDF) and dense vectors (Word2vec).
- The sparse vectors approach uses simple preprocessing with a few engineered features and then TF-IDF. You should use this with simple ML algorithms like `Naive Bayes`, `Logistic Regression`, simple `Neural Networks`. 
- The dense vectors approach uses simple preprocessing and then train the Word2vec model to get the embeddings, after that use the Sentence Transformer to get the final embeddings. You should use this with `Transformers`.
# Important note
The details of the pre-processing are provided inside the folders `preprocessing_tfidf` and `preprocessing_word2vec` but you DON'T need to read them all. If you just want to get the data and train the models you just need to look into the 2 files: `load_data_tfidf.ipynb` and `load_data_word2vec.ipynb`. Details of library requirements and how to load the data are in those 2 files.