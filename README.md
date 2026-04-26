<div align="center">

<br/>

<!-- Logo / wordmark -->
<img src="https://img.shields.io/badge/SENTIENT-0b0c0f?style=for-the-badge&labelColor=0b0c0f&color=c9b899&logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjgiIGhlaWdodD0iMjgiIHZpZXdCb3g9IjAgMCAyOCAyOCIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48Y2lyY2xlIGN4PSIxNCIgY3k9IjE0IiByPSIxMyIgc3Ryb2tlPSIjYzliODk5IiBzdHJva2Utd2lkdGg9IjEuNSIvPjxjaXJjbGUgY3g9IjE0IiBjeT0iMTQiIHI9IjUiIGZpbGw9IiNjOWI4OTkiLz48bGluZSB4MT0iMTQiIHkxPSIxIiB4Mj0iMTQiIHkyPSI2IiBzdHJva2U9IiNjOWI4OTkiIHN0cm9rZS13aWR0aD0iMS41Ii8+PGxpbmUgeDE9IjE0IiB5MT0iMjIiIHgyPSIxNCIgeTI9IjI3IiBzdHJva2U9IiNjOWI4OTkiIHN0cm9rZS13aWR0aD0iMS41Ii8+PGxpbmUgeDE9IjEiIHkxPSIxNCIgeDI9IjYiIHkyPSIxNCIgc3Ryb2tlPSIjYzliODk5IiBzdHJva2Utd2lkdGg9IjEuNSIvPjxsaW5lIHgxPSIyMiIgeTE9IjE0IiB4Mj0iMjciIHkyPSIxNCIgc3Ryb2tlPSIjYzliODk5IiBzdHJva2Utd2lkdGg9IjEuNSIvPjwvc3ZnPg==" alt="Sentient"/>

<h1>Sentient — AI Sentiment Analyzer</h1>

<p>Real-time consumer sentiment analysis powered by NLP and served through a refined, production-grade web UI.</p>

<br/>

<!-- Badges row 1: stack -->
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=flat-square&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.x-154F5B?style=flat-square)
![Chart.js](https://img.shields.io/badge/Chart.js-4.x-FF6384?style=flat-square&logo=chart.js&logoColor=white)

<!-- Badges row 2: meta -->
![Dataset](https://img.shields.io/badge/Dataset-Amazon%20Reviews%20400K-c9b899?style=flat-square)
![Model](https://img.shields.io/badge/Model-Naive%20Bayes%20%7C%20TF--IDF-5fce8a?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-e05c5c?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-5fce8a?style=flat-square)

<br/><br/>

</div>

---

## Overview

**Sentient** is a full-stack NLP web application that classifies product reviews as **positive** or **negative** in real time. Text is preprocessed through a stopword-removal and Porter-stemming pipeline, vectorized with TF-IDF (3,000 unigram + bigram features), and scored by a Multinomial Naive Bayes model trained on 400,000 Amazon product reviews. Results surface with confidence score, probability breakdown, and an animated doughnut chart — all inside a dark editorial UI with zero dependencies beyond Flask.

```
review text  →  preprocess  →  TF-IDF  →  Naive Bayes  →  { label, prob_pos, prob_neg, confidence }
```

---

## Features

- **Dual-model training** — Logistic Regression and Naive Bayes are both trained; the best-accuracy model is saved automatically
- **TF-IDF vectorizer** — 3,000 features, (1, 2)-gram range, fitted on the full corpus and serialised alongside the model
- **NLTK preprocessing** — lowercasing, regex cleaning, stopword removal, Porter stemming
- **REST API** — single `/predict` POST endpoint returns JSON with prediction, confidence, and per-class probabilities
- **Live UI** — sentiment gauge, animated confidence count-up, doughnut chart, and processed token preview
- **Analysis output** — training run generates `outputs/analysis.png` with sentiment distribution, confusion matrix, ROC curve, and word cloud

---

## Project Structure

```
sentient/
├── app.py                  # Flask application & /predict endpoint
├── train_model.py          # Training pipeline — runs once to produce artifacts
├── requirements.txt
│
├── data/                   # ⚠ not committed — download dataset from Kaggle (see below)
│   └── amazon_reviews.csv
│
├── templates/
│   └── index.html          # Jinja2 template — single page UI
│
├── static/
│   ├── style.css           # Design system — CSS custom properties, dark theme
│   └── main.js             # Fetch, Chart.js rendering, UI state
│
└── outputs/
    └── analysis.png        # Generated after training
```

> `model.pkl` and `vectorizer.pkl` are also not committed — they are produced locally by running `train_model.py`.

---

## Quickstart

### 1 — Clone and install

```bash
git clone https://github.com/<your-username>/sentient.git
cd sentient
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — Download the dataset

The dataset is not included in this repo due to its size. Download it from Kaggle and place it at `data/amazon_reviews.csv`.

[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/walimuhammadahmad/amazone-reviews)

```
sentient/
└── data/
    └── amazon_reviews.csv   ← place it here
```

### 3 — Train the model

```bash
python train_model.py
```

The script runs through six stages and prints progress to stdout. On completion it saves `model.pkl`, `vectorizer.pkl`, and `outputs/analysis.png`.

```
============================================================
🔥 TRAINING SENTIMENT ANALYSIS MODEL
============================================================

[1/6] Loading dataset...     Total samples: 400000
[2/6] Cleaning text...
[3/6] Vectorizing text...    Feature shape: (400000, 3000)
[4/6] Splitting data...
[5/6] Training models...
[6/6] Saving model...

🏆 Best Model: Naive Bayes
✅ TRAINING COMPLETE
```

### 4 — Run the server

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## API Reference

### `POST /predict`

Classify a review string.

**Request**

```http
POST /predict
Content-Type: application/json

{
  "review": "Absolutely love this product — fast shipping and great quality."
}
```

**Response**

```json
{
  "prediction":    1,
  "confidence":    0.9231,
  "prob_pos":      0.9231,
  "prob_neg":      0.0769,
  "cleaned_text":  "absolut love product fast ship great qualiti"
}
```

| Field | Type | Description |
|---|---|---|
| `prediction` | `int` | `1` = Positive, `0` = Negative |
| `confidence` | `float` | Probability of the predicted class |
| `prob_pos` | `float` | P(Positive) |
| `prob_neg` | `float` | P(Negative) |
| `cleaned_text` | `string` | Stemmed tokens after preprocessing |

### `GET /health`

Returns `{"status": "running"}` — useful for uptime checks.

---

## Model Details

| Property | Value |
|---|---|
| Algorithm | Multinomial Naive Bayes |
| Vectorizer | TF-IDF, max 3,000 features, ngram (1, 2) |
| Train / test split | 80 / 20, stratified |
| Preprocessing | Lowercase → regex clean → stopword removal → Porter stemmer |
| Dataset | Amazon product reviews, 400,000 samples |
| Baseline comparison | Logistic Regression (max_iter=1000) |
| Serialisation | `pickle` → `model.pkl`, `vectorizer.pkl` |

---

## Training Output

Running `train_model.py` produces `outputs/analysis.png` containing four plots:

| Plot | What it shows |
|---|---|
| Sentiment Distribution | Class balance across the full dataset |
| Confusion Matrix | TP / FP / FN / TN on the 20% test split |
| ROC Curve | AUC score for the best model |
| Word Cloud | Most frequent stemmed tokens in the corpus |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.9+, Flask |
| ML | scikit-learn, NLTK |
| Data | pandas, NumPy |
| Visualisation (training) | Matplotlib, Seaborn, WordCloud |
| Frontend | Vanilla JS, Chart.js |
| Typography | Playfair Display, DM Sans, DM Mono |

---

## Requirements

```
flask
pandas
numpy
scikit-learn
nltk
matplotlib
seaborn
wordcloud
scipy
```

Install all with:

```bash
pip install -r requirements.txt
```

---

## License

MIT — see [`LICENSE`](LICENSE) for details.

---

<div align="center">

Built by **Sabir Qadar** &nbsp;·&nbsp; AI Project

</div>
