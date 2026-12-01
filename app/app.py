"""Flask web application for Arabic emotion detection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify, render_template, request  # noqa: E402

from src.predict import predict_batch, predict_emotion  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__)

EMOJI = {
    "anger": "😡",
    "joy": "😀",
    "sadness": "😢",
    "love": "❤️",
    "fear": "😨",
    "neutral": "😐",
}
AR_NAMES = {
    "anger": "غضب",
    "joy": "فرح",
    "sadness": "حزن",
    "love": "حب",
    "fear": "خوف",
    "neutral": "محايد",
}


@app.route("/")
def index():
    metrics = {}
    mpath = ROOT / "models" / "metrics.json"
    if mpath.exists():
        metrics = json.loads(mpath.read_text())
    return render_template(
        "index.html", emoji=EMOJI, ar_names=AR_NAMES, metrics=metrics
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "field 'text' is required"}), 400
    res = predict_emotion(text)
    res["emoji"] = EMOJI.get(res["emotion"], "❓")
    res["emotion_ar"] = AR_NAMES.get(res["emotion"], "")
    return jsonify(res)


@app.route("/api/batch", methods=["POST"])
def api_batch():
    data = request.get_json(silent=True) or {}
    texts = data.get("texts") or []
    if isinstance(texts, str):
        texts = [t for t in texts.splitlines() if t.strip()]
    results = predict_batch(list(texts))
    for r in results:
        r["emoji"] = EMOJI.get(r["emotion"], "❓")
        r["emotion_ar"] = AR_NAMES.get(r["emotion"], "")
    return jsonify({"results": results})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    # use_reloader=False is important when running under a debugger
    # (VS Code "Run and Debug" / debugpy): the Flask reloader spawns a
    # second process which breaks debugpy's thread enumeration and causes
    # internal pydevd tracebacks like `make_list_threads_message` errors.
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
