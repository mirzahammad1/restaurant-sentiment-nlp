![Restaurant Sentiment NLP](assets/banner.png)

# Restaurant Reviews Sentiment Analysis (NLP)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%7C%20Word2Vec-4B8BBE.svg)](https://scikit-learn.org/)

An end-to-end **Natural Language Processing (NLP)** sentiment classification benchmark comparing **generative vs. discriminative** classifiers and **sparse (TF-IDF / Bag-of-Words) vs. dense (Word2Vec)** text representations on 1,000 balanced restaurant customer reviews.

---

## NLP Pipeline

```mermaid
flowchart LR
    Raw["Reviews TSV (data/restaurant_reviews.tsv)"] --> Clean["Text Normalization (Lowercase, Regex, Stopwords, Lemmatization)"]
    Clean --> Sparse["Sparse Features (BoW / TF-IDF 1-2 grams)"]
    Clean --> Dense["Dense Embeddings (Word2Vec Document Vectors)"]
    Sparse --> NB["Multinomial Naive Bayes (~77% Acc)"]
    Sparse --> LR1["Logistic Regression (~80% Acc — Best)"]
    Dense --> LR2["Logistic Regression (~73% Acc)"]
```

---

## Benchmark Results

| Model | Feature Representation | Accuracy |
| :--- | :--- | :---: |
| **Multinomial Naïve Bayes** | TF-IDF (Unigram + Bigram) | ~77% |
| **Logistic Regression (Selected)** | **TF-IDF (Unigram + Bigram)** | **~80%** |
| **Logistic Regression** | Word2Vec Embeddings | ~73% |

**Key Takeaway**: Sparse TF-IDF features paired with Logistic Regression outperformed custom-trained Word2Vec embeddings on short, keyword-dense customer reviews while offering superior inference speed and feature-level interpretability.

---

## Project Structure

```text
restaurant-sentiment-nlp/
├── data/
│   └── restaurant_reviews.tsv          # 1,000 labeled reviews (500 positive / 500 negative)
├── notebooks/
│   └── sentiment_analysis_nlp.ipynb    # Preprocessing, feature engineering & model benchmark
├── requirements.txt
├── .gitignore
├── LICENSE                             # MIT License
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/mirzahammad1/restaurant-sentiment-nlp.git
cd restaurant-sentiment-nlp

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook notebooks/sentiment_analysis_nlp.ipynb
```

---

## Model Comparison Visual

![NLP Model Benchmark](assets/model_benchmark.png)

---

## License

This project is licensed under the [MIT License](LICENSE).
