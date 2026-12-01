"""Model loading & inference for the Arabic emotion detector."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .train_model import EMOTIONS, normalize_arabic

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "emotion_model.joblib"

_BUNDLE = None


def get_bundle():
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{MODEL_PATH} not found. Run: python -m src.scrape_data && python -m src.train_model"
            )
        _BUNDLE = joblib.load(MODEL_PATH)
    return _BUNDLE


def predict_emotion(text: str) -> dict:
    """Return top prediction + full probability distribution."""
    bundle = get_bundle()
    clean = normalize_arabic(text)
    if not clean:
        return {
            "emotion": "neutral",
            "confidence": 0.0,
            "scores": {e: 0.0 for e in EMOTIONS},
        }
    pipe = bundle["pipeline"]
    probs = pipe.predict_proba([clean])[0]
    labels = list(pipe.classes_)
    scores = {EMOTIONS[labels.index(l)]: float(p) for l, p in zip(labels, probs)}
    # make sure every canonical label appears
    for e in EMOTIONS:
        scores.setdefault(e, 0.0)
    best = max(scores, key=scores.get)
    return {
        "emotion": best,
        "confidence": round(scores[best], 4),
        "scores": {k: round(v, 4) for k, v in sorted(scores.items(), key=lambda x: -x[1])},
    }


def predict_batch(texts: list[str]) -> list[dict]:
    bundle = get_bundle()
    pipe = bundle["pipeline"]
    clean = [normalize_arabic(t) or " " for t in texts]
    proba = pipe.predict_proba(clean)
    labels = list(pipe.classes_)
    out = []
    for row in proba:
        scores = {EMOTIONS[labels.index(l)]: float(p) for l, p in zip(labels, row)}
        best = max(scores, key=scores.get)
        out.append(
            {
                "emotion": best,
                "confidence": round(scores[best], 4),
                "scores": {k: round(v, 4) for k, v in sorted(scores.items(), key=lambda x: -x[1])},
            }
        )
    return out
