import pandas as pd
import numpy as np
import re
import pickle
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, roc_curve, auc
)
from wordcloud import WordCloud

# ─────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────
print("=" * 60)
print("🔥 TRAINING SENTIMENT ANALYSIS MODEL")
print("=" * 60)

nltk.download("stopwords", quiet=True)

# ─────────────────────────────────────────────
# LOAD DATASET
# ─────────────────────────────────────────────
print("\n[1/6] Loading dataset...")

df = pd.read_csv("data/amazon_reviews.csv")
df.rename(columns={
    "Review": "review",
    "Label": "sentiment"
}, inplace=True)
# Ensure correct columns
if "review" not in df.columns or "sentiment" not in df.columns:
    raise Exception("CSV must contain 'review' and 'sentiment' columns")

df = df[["review", "sentiment"]].dropna()

print(f"Total samples: {len(df)}")

# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
print("\n[2/6] Cleaning text...")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)

df["cleaned"] = df["review"].astype(str).apply(preprocess)

print("Sample cleaned text:")
print(df["cleaned"].iloc[0])

# ─────────────────────────────────────────────
# TF-IDF
# ─────────────────────────────────────────────
print("\n[3/6] Vectorizing text...")

vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
X = vectorizer.fit_transform(df["cleaned"])
y = df["sentiment"]

print(f"Feature shape: {X.shape}")

# ─────────────────────────────────────────────
# TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
print("\n[4/6] Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
print("\n[5/6] Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB()
}

results = {}

for name, model in models.items():
    print(f"\n── {name} ──")

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    results[name] = {
        "model": model,
        "accuracy": acc,
        "preds": preds
    }

    print(f"Accuracy: {acc:.2%}")
    print(classification_report(y_test, preds))

# ─────────────────────────────────────────────
# SELECT BEST MODEL
# ─────────────────────────────────────────────
best_model_name = max(results, key=lambda x: results[x]["accuracy"])
best_model = results[best_model_name]["model"]

print(f"\n🏆 Best Model: {best_model_name}")

# ─────────────────────────────────────────────
# SAVE MODEL
# ─────────────────────────────────────────────
print("\n[6/6] Saving model...")

pickle.dump(best_model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Saved model.pkl and vectorizer.pkl")

# ─────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n📊 Generating visualizations...")

plt.figure(figsize=(12, 10))

# 1. Sentiment Distribution
plt.subplot(2,2,1)
sns.countplot(x=df['sentiment'])
plt.title("Sentiment Distribution")

# 2. Confusion Matrix
plt.subplot(2,2,2)
cm = confusion_matrix(y_test, results[best_model_name]["preds"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")

# 3. ROC Curve
plt.subplot(2,2,3)
if hasattr(best_model, "predict_proba"):
    probs = best_model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.legend()
    plt.title("ROC Curve")
else:
    plt.text(0.3, 0.5, "ROC not available", fontsize=12)

# 4. WordCloud
plt.subplot(2,2,4)
text = " ".join(df["cleaned"])
wc = WordCloud(width=400, height=300, background_color="white").generate(text)
plt.imshow(wc)
plt.axis("off")
plt.title("Top Keywords")

plt.tight_layout()
plt.savefig("outputs/analysis.png")
print("Saved: outputs/analysis.png")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE")
print(f"Best Model: {best_model_name}")
print("=" * 60)