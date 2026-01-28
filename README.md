# Restaurant-Reviews-Sentiment-Analysis NLP Project
**Text Classification Pipeline & Word Embedding Exploration**

---

## 📌 Project Overview

This project implements an **end-to-end Natural Language Processing (NLP) pipeline** to automatically classify restaurant customer reviews as **positive** or **negative**.

### 🎯 Real-World Use Case

**Stakeholders:** Restaurant owners, food delivery platforms, customer experience teams

**Problem:**
Manually analyzing hundreds of customer reviews is time-consuming and error-prone.

**Solution:**
A machine-learning based sentiment classification system that:

* Automatically labels reviews as positive or negative
* Helps identify customer satisfaction trends
* Supports data-driven service improvement decisions

The project demonstrates and compares **generative vs discriminative models** and **sparse vs dense text representations**.

---

## 📊 Dataset Description

* **Dataset Name:** Restaurant Reviews Dataset
* **File:** `Restaurant_Reviews.tsv`
* **Source:** https://www.kaggle.com/datasets/mawro73/restaurant-reviews-for-nlp/data
* **Format:** Tab-Separated Values (TSV)

### Dataset Characteristics

| Feature          | Description            |
| ---------------- | ---------------------- |
| Total Reviews    | 1,000                  |
| Positive Reviews | 500                    |
| Negative Reviews | 500                    |
| Class Balance    | Perfectly balanced     |
| Text Length      | Short customer reviews |

### Columns

| Column   | Description                                      |
| -------- | ------------------------------------------------ |
| `Review` | Customer review text                             |
| `Liked`  | Sentiment label (`1` = Positive, `0` = Negative) |

---

## ⚙️ Steps to Run the Project

### 1️⃣ Environment Setup

Install required Python libraries:

```bash
pip install pandas numpy scikit-learn nltk gensim matplotlib
```

---

### 2️⃣ Dataset Placement

Ensure the dataset file is located at:

```text
/mnt/data/Restaurant_Reviews.tsv
```

(Or update the path in the code if running locally.)

---

### 3️⃣ Run the Notebook / Script

Execute the code in the following order:

1. **Load Dataset**
2. **Exploratory Data Analysis (EDA)**
3. **Text Preprocessing**

   * Lowercasing
   * Regex cleaning
   * Stop-word removal
   * Lemmatization
4. **Feature Engineering**

   * Bag-of-Words
   * TF-IDF (unigram + bigram)
   * Word2Vec document embeddings
5. **Model Training**

   * Multinomial Naïve Bayes
   * Logistic Regression (sparse & dense)
6. **Evaluation**

   * Accuracy
   * Precision
   * Recall
   * F1-Score

---

### 4️⃣ Reproducibility

* Random seed is fixed (`SEED = 42`)
* Modular preprocessing and feature functions
* Deterministic train-test split

---

## 📈 Results Summary

| Model                   | Feature Representation | Accuracy         |
| ----------------------- | ---------------------- | ---------------- |
| Multinomial Naïve Bayes | TF-IDF                 | ~0.77            |
| Logistic Regression     | TF-IDF                 | **~0.80 (Best)** |
| Logistic Regression     | Word2Vec               | ~0.73            |

### Key Observations

* **TF-IDF + Logistic Regression** achieved the best performance.
* **Naïve Bayes** performed well due to short, keyword-driven reviews.
* **Word2Vec embeddings** were less effective because of limited context in short texts.
* Sparse models offered better **interpretability and speed**.

---

## 🧠 Learning Outcomes

* Built a reusable NLP preprocessing pipeline
* Compared **generative vs discriminative** classifiers
* Analyzed **sparse vs dense** text representations
* Evaluated models using standard NLP metrics
* Applied NLP concepts to a **real-world business problem**

---

## 📎 Future Improvements

* Use **pre-trained embeddings** (GloVe, FastText)
* Add **Markov chain text generation**
* Experiment with **BERT / sentence transformers**
* Deploy as a **web app (Streamlit / Gradio)**

---
