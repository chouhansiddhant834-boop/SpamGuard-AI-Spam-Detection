"""
Email & SMS Spam Detection using Machine Learning and NLP
Run: python train_model.py
Dataset: UCI SMS Spam Collection (downloaded automatically where internet is available).
Optional email CSV: columns text,label (labels: spam/ham).
"""
from pathlib import Path
import urllib.request
import zipfile
import io
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             f1_score)
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
for p in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    p.mkdir(exist_ok=True)

UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
UCI_LOCAL = DATA_DIR / "SMSSpamCollection"

def load_sms_dataset():
    """Download UCI SMS Spam Collection; use local file if already present."""
    if UCI_LOCAL.exists():
        df = pd.read_csv(UCI_LOCAL, sep="\t", header=None, names=["label", "text"], encoding="latin-1")
        return df[["text", "label"]]
    try:
        with urllib.request.urlopen(UCI_URL, timeout=25) as response:
            raw = response.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            member = next(n for n in zf.namelist() if n.endswith("SMSSpamCollection"))
            content = zf.read(member)
        UCI_LOCAL.write_bytes(content)
        df = pd.read_csv(io.BytesIO(content), sep="\t", header=None,
                         names=["label", "text"], encoding="latin-1")
        return df[["text", "label"]]
    except Exception as exc:
        raise RuntimeError(
            "Could not download UCI dataset. Put the UCI file at data/SMSSpamCollection "
            "or provide a labelled CSV with columns text,label. Original error: " + str(exc)
        )

def load_optional_email_csv(path):
    """Optional labelled email dataset; expected columns text,label."""
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    text_col = lower.get("text") or lower.get("message") or lower.get("email")
    label_col = lower.get("label") or lower.get("category") or lower.get("class")
    if not text_col or not label_col:
        raise ValueError("Email CSV must contain text/message/email and label/category/class columns.")
    return df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})

def clean_dataset(df):
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    mapping = {"spam": "spam", "ham": "ham", "legitimate": "ham",
               "not spam": "ham", "0": "ham", "1": "spam"}
    df["label"] = df["label"].map(mapping)
    df = df.dropna(subset=["label"])
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    if df["label"].nunique() != 2:
        raise ValueError("Dataset must contain both classes: spam and ham.")
    return df

def build_pipeline(model_name="Linear SVM"):
    tfidf = TfidfVectorizer(lowercase=True, stop_words="english",
                            ngram_range=(1, 2), max_features=30000,
                            strip_accents="unicode", sublinear_tf=True)
    if model_name == "Naive Bayes":
        clf = MultinomialNB(alpha=0.5)
    elif model_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=1500, class_weight="balanced",
                                 random_state=RANDOM_STATE)
    else:
        clf = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
    return Pipeline([("tfidf", tfidf), ("classifier", clf)])

def main():
    print("Loading SMS dataset...")
    data = load_sms_dataset()
    email_path = DATA_DIR / "email_dataset.csv"
    email_df = load_optional_email_csv(email_path)
    if email_df is not None:
        data = pd.concat([data, email_df], ignore_index=True)
        print(f"Added {len(email_df)} labelled email records.")
    data = clean_dataset(data)
    print("Dataset shape:", data.shape)
    print(data["label"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.20,
        random_state=RANDOM_STATE, stratify=data["label"]
    )

    models = {
        "Naive Bayes": build_pipeline("Naive Bayes"),
        "Logistic Regression": build_pipeline("Logistic Regression"),
        "Linear SVM": build_pipeline("Linear SVM"),
    }
    results = []
    fitted = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, pos_label="spam", zero_division=0),
            "Recall": recall_score(y_test, pred, pos_label="spam", zero_division=0),
            "F1-score": f1_score(y_test, pred, pos_label="spam", zero_division=0)
        }
        results.append(row)
        fitted[name] = model
        print(classification_report(y_test, pred, zero_division=0))
        cm = confusion_matrix(y_test, pred, labels=["ham", "spam"])
        plt.figure(figsize=(4.8, 3.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
        plt.xlabel("Predicted"); plt.ylabel("Actual")
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close()

    results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON\n", results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]
    best_model = fitted[best_name]
    joblib.dump(best_model, MODEL_DIR / "spam_detector.joblib")
    (MODEL_DIR / "best_model.txt").write_text(best_name, encoding="utf-8")

    # Save a truthful run summary for the report.
    summary = {
        "dataset_rows": int(len(data)),
        "ham_count": int((data.label == "ham").sum()),
        "spam_count": int((data.label == "spam").sum()),
        "best_model": best_name,
        "test_rows": int(len(y_test)),
        "best_accuracy": float(results_df.iloc[0]["Accuracy"]),
        "best_precision": float(results_df.iloc[0]["Precision"]),
        "best_recall": float(results_df.iloc[0]["Recall"]),
        "best_f1": float(results_df.iloc[0]["F1-score"])
    }
    pd.Series(summary).to_json(OUTPUT_DIR / "run_summary.json", indent=2)
    print("\nSaved model to models/spam_detector.joblib")
    print("Saved evaluation outputs to outputs/")

    # Demonstration predictions (not a substitute for testing on new real-world data).
    samples = [
        "Congratulations! You have won a free prize. Claim now.",
        "Hi, are we still meeting for lunch today?"
    ]
    print("\nDEMO PREDICTIONS")
    for message in samples:
        print(best_model.predict([message])[0].upper(), ":", message)

if __name__ == "__main__":
    main()
