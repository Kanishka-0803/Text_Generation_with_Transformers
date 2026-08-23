# Hands-on: Sentiment Analysis with Word Embeddings and Transformers

## Overview
This notebook builds and compares sentiment analysis models for movie reviews using two different text embedding approaches: **Word2Vec** and **Sentence Transformers**. Each embedding method is paired with two classifiers — a **Random Forest** and a **Neural Network** — resulting in four models whose performance is compared at the end.

## Problem Statement
Manually analyzing large volumes of movie reviews to gauge audience sentiment is time-consuming. This notebook develops AI-based sentiment analysis models to classify reviews as positive or negative, which can help inform marketing and content decisions in the entertainment industry.

## Dataset
- `movie_review.csv` — loaded from Google Drive (`/content/drive/MyDrive/GenAI/Movie_Review/movie_review.csv`)
- **Columns:**
  - `review`: text of the movie review
  - `sentiment`: 0 = negative, 1 = positive
- ~10,000 rows, no missing values; duplicates are dropped during cleaning.

## Requirements
Install dependencies (as specified in the notebook):
```bash
pip install numpy==1.26.4 \
            scikit-learn==1.6.1 \
            scipy==1.13.1 \
            gensim==4.3.3 \
            sentence-transformers==3.4.1 \
            pandas==2.2.2 \
            accelerate==1.7.0 \
            sentencepiece==0.2.0
```
Also uses: `matplotlib`, `seaborn`, `tensorflow`/`keras` (for the neural network models).

Designed to run on **Google Colab** (uses `google.colab.drive.mount`), so update the data path if running locally.

## Workflow

### 1. Data Overview
- Load and inspect the dataset (shape, nulls, duplicates)
- Drop duplicate reviews and reset index
- Visualize sentiment class distribution (roughly balanced)

### 2. Word2Vec Embeddings
- Train a `Word2Vec` model (Gensim) on the review corpus (vector size = 300)
- Generate document-level embeddings by averaging word vectors per review
- **Random Forest** classifier on Word2Vec features → train/test accuracy + confusion matrix
- **Neural Network** (Dense layers with dropout) on Word2Vec features → train/test accuracy + confusion matrix

### 3. Sentence Transformer Embeddings
- Use the pretrained `all-MiniLM-L6-v2` model (`sentence-transformers`) to generate 384-dim sentence embeddings directly from raw review text
- **Random Forest** classifier on transformer embeddings → train/test accuracy + confusion matrix
- **Neural Network** (Dense layers with dropout) on transformer embeddings → train/test accuracy + confusion matrix

### 4. Model Performance Comparison
Compares train/test accuracy across all four model combinations:
- Word2Vec + Random Forest
- Sentence Transformer + Random Forest
- Word2Vec + Neural Network
- Sentence Transformer + Neural Network

### 5. Conclusion
Summarizes how embedding technique (Word2Vec vs. Sentence Transformers) and model choice (Random Forest vs. Neural Network) affect sentiment classification performance, noting that the pretrained transformer model is used out-of-the-box without fine-tuning.
