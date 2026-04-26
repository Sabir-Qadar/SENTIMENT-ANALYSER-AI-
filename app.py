from flask import Flask, render_template, request, jsonify
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ─────────────────────────────────────────────
# INITIAL SETUP
# ─────────────────────────────────────────────
app = Flask(__name__)

# Download NLTK resources (safe if already installed)
nltk.download("stopwords", quiet=True)

# Load trained model + vectorizer
try:
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
except Exception as e:
    print("❌ Error loading model/vectorizer:", e)
    model = None
    vectorizer = None

# Text preprocessing tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# ─────────────────────────────────────────────
# PREPROCESS FUNCTION
# ─────────────────────────────────────────────
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

# Home page
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# API route for prediction (used by JS)
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "review" not in data:
            return jsonify({"error": "No review provided"}), 400

        text = data["review"].strip()

        if text == "":
            return jsonify({"error": "Empty input"}), 400

        if model is None or vectorizer is None:
            return jsonify({"error": "Model not loaded"}), 500

        # Preprocess
        cleaned = preprocess(text)

        # Vectorize
        vec = vectorizer.transform([cleaned])

        # Predict
        pred = model.predict(vec)[0]

        # Probabilities (safe handling)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(vec)[0]
            prob_neg = float(prob[0])
            prob_pos = float(prob[1])
            confidence = float(max(prob))
        else:
            # fallback if model doesn't support predict_proba
            prob_neg = 0.5
            prob_pos = 0.5
            confidence = 0.5

        return jsonify({
            "prediction": int(pred),
            "confidence": confidence,
            "prob_pos": prob_pos,
            "prob_neg": prob_neg,
            "cleaned_text": cleaned
        })

    except Exception as e:
        return jsonify({
            "error": "Something went wrong",
            "details": str(e)
        }), 500


# Health check route (optional but professional)
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "running"})


# ─────────────────────────────────────────────
# RUN APP
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)