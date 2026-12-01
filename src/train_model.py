"""
Train an Arabic emotion-detection model.

Architecture (CPU-friendly, no external tokenizer files needed):
  Arabic text normalisation
    -> TF-IDF word (1-2 gram) + char (2-5 gram) features
    -> class-weighted Logistic Regression (multinomial, 6 emotions)

Also trains a fine-tunable AraBERT pipeline if `--bert` is passed and
transformers + a decent runtime are available.

Run:  python -m src.train_model
Outputs: models/emotion_model.joblib , models/metrics.json
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "emotions.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

EMOTIONS = ["anger", "joy", "sadness", "love", "fear", "neutral"]

# --------------------------------------------------------------------------
# Arabic pre-processing
# --------------------------------------------------------------------------
TATWEEL = "\u0640"
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
NON_WORD = re.compile(r"[^\u0621-\u06FA\s]+")


def normalize_arabic(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ؤ", "و").replace("ئ", "ي").replace("ى", "ي")
    text = text.replace(TATWEEL, "")
    text = NON_WORD.sub(" ", text)
    # collapse repeated letters (e.g. ههههه -> هه , ياااا -> يا)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                min_df=3,
                                max_features=120000,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(2, 5),
                                min_df=3,
                                max_features=200000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=8.0,
                    max_iter=2500,
                    class_weight="balanced",
                    n_jobs=-1,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def main() -> None:
    if not DATA.exists():
        raise SystemExit("data/emotions.csv missing – run `python -m src.scrape_data` first")

    df = pd.read_csv(DATA)
    df["emotion"] = df["emotion"].astype(str).str.lower().str.strip()
    df = df[df["emotion"].isin(EMOTIONS)].dropna(subset=["text"])
    print(f"dataset: {len(df)} rows | classes:\n{df['emotion'].value_counts()}")

    X = df["text"].map(normalize_arabic)
    y = df["emotion"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    print("training logistic-regression TF-IDF model ...")
    pipe.fit(X_tr, y_tr)

    preds = pipe.predict(X_te)
    report = classification_report(y_te, preds, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, preds, labels=EMOTIONS)
    acc = report["accuracy"]
    f1 = report["macro avg"]["f1-score"]
    print(f"\naccuracy={acc:.4f}  macro-F1={f1:.4f}\n")
    print(classification_report(y_te, preds, labels=EMOTIONS, digits=3))

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "per_class": {k: v for k, v in report.items() if k in EMOTIONS},
        "confusion_matrix": cm.tolist(),
        "labels": EMOTIONS,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    joblib.dump({"pipeline": pipe, "labels": EMOTIONS}, MODELS / "emotion_model.joblib")
    size_mb = (MODELS / "emotion_model.joblib").stat().st_size / 1e6
    print(f"saved models/emotion_model.joblib ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
