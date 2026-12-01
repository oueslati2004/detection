"""
Data collection / web-scraping for Arabic emotion detection.

Sources (all public):

1. UBC-NLP "Lama" distant-supervision dataset
   https://github.com/UBC-NLP/ara_emotion_naacl2018
   -> ~182k labelled (tweet_id, emotion_category) pairs.  The actual tweet
      TEXT is recovered here by scraping Twitter's public syndication
      endpoint (cdn.syndication.twimg.com/tweet-result).

2. HuggingFace `noueeem/Emotion_Annotated_Arabic_Tweets`
   -> 2.5k human-annotated Arabic tweets with emotions.

3. HuggingFace `asas-ai/Arabic-Poem-Emotion`
   -> ~9.4k Arabic poems labelled sad / love / joy.

Run:  python -m src.scrape_data
Outputs: data/raw/*, data/emotions.csv
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "data" / "emotions.csv"

UA = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}

# Canonical label set used by the application
EMOTIONS = ["anger", "joy", "sadness", "love", "fear", "neutral"]


def _get(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout).read()


def _download_cached(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[cache] {dest.name}")
        return True
    try:
        data = _get(url, timeout=120)
        dest.write_bytes(data)
        print(f"[downloaded] {dest.name} ({len(data) / 1e6:.1f} MB)")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL download] {dest.name}: {e}")
        return False


# ---------------------------------------------------------------------------
# 1. Live tweet scraping via the public syndication endpoint
# ---------------------------------------------------------------------------
_ARABIC = re.compile(r"[\u0600-\u06FF]")


def _token(tweet_id: str) -> str:
    """Token required by cdn.syndication.twimg.com."""
    try:
        return format((int(tweet_id) / 1e15) * math.pi, "f")[2:8]
    except (ValueError, TypeError):
        return "a"


def fetch_tweet_text(tweet_id: str) -> str | None:
    url = (
        "https://cdn.syndication.twimg.com/tweet-result"
        f"?id={tweet_id}&token={_token(str(tweet_id))}&lang=ar"
    )
    try:
        j = json.loads(_get(url, timeout=10))
        text = j.get("text") or j.get("full_text")
        if text and _ARABIC.search(text):
            return text.replace("\n", " ").strip()
    except Exception:  # noqa: BLE001
        pass
    return None


# Map the Lama dataset's emotion categories onto our 6 core emotions.
# Without this mapping most Lama rows are dropped (their labels are e.g.
# happiness/surprise/disgust instead of joy/surprise/...), which leaves the
# final dataset badly imbalanced.
LAMA_MAP = {
    "anger": "anger",
    "happiness": "joy",
    "joy": "joy",
    "sadness": "sadness",
    "love": "love",
    "fear": "fear",
    "surprise": "neutral",
    "neutral": "neutral",
}


def scrape_lama_texts(limit: int = 60000, workers: int = 24) -> pd.DataFrame:
    """Scrape the actual tweet texts for the Lama distant-supervision labels."""
    lama = RAW / "lama_dist.csv"
    if not _download_cached(
        "https://raw.githubusercontent.com/UBC-NLP/ara_emotion_naacl2018/master/"
        "datasets/Lama_dist_dataset.csv",
        lama,
    ):
        return pd.DataFrame(columns=["text", "emotion", "source"])

    df = pd.read_csv(lama)
    df["emotion_category"] = df["emotion_category"].astype(str).str.lower().str.strip()
    df["emotion_category"] = df["emotion_category"].map(LAMA_MAP)
    df = df.dropna(subset=["emotion_category"])
    per_class = max(1, limit // df["emotion_category"].nunique())
    df = (
        df.groupby("emotion_category", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), per_class), random_state=42))
    )
    ids = [str(i) for i in df["tweet_id"].tolist()]
    labels = df["emotion_category"].tolist()

    rows, done = [], 0
    t0 = time.time()

    def work(pair):
        tid, lab = pair
        return fetch_tweet_text(tid), lab

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for text, lab in ex.map(work, zip(ids, labels)):
            done += 1
            if done % 5000 == 0:
                rate = done / (time.time() - t0)
                print(f"  scraped {done}/{len(ids)}  ok={len(rows)}  ({rate:.0f} req/s)")
            if text and len(text) > 3:
                rows.append({"text": text, "emotion": lab, "source": "twitter_scrape"})

    out = pd.DataFrame(rows)
    out.to_csv(RAW / "lama_scraped.csv", index=False)
    print(f"[scrape] recovered {len(out)} live Arabic tweets from {len(ids)} ids")
    return out


# ---------------------------------------------------------------------------
# 2. Emotion-annotated Arabic tweets (HuggingFace)
# ---------------------------------------------------------------------------
def load_hf_tweets() -> pd.DataFrame:
    dest = RAW / "hf_emotion_tweets.csv"
    if not _download_cached(
        "https://huggingface.co/datasets/noueeem/Emotion_Annotated_Arabic_Tweets/"
        "resolve/main/exalt_nourhene_arabic_annotations.csv",
        dest,
    ):
        return pd.DataFrame(columns=["text", "emotion", "source"])
    df = pd.read_csv(dest, sep="\t")
    df["emotion"] = df["sentiment"].astype(str).str.strip("[]' ").str.lower()
    df = df[df["emotion"].isin(EMOTIONS)]
    df = df[["text", "emotion"]].copy()
    df["source"] = "hf_annotated_tweets"
    return df


# ---------------------------------------------------------------------------
# 3. Arabic poem emotions (HuggingFace parquet) mapped onto core emotions
# ---------------------------------------------------------------------------
POEM_MAP = {"sad": "sadness", "love": "love", "joy": "joy"}


def load_poems(per_class: int = 4000) -> pd.DataFrame:
    dest = RAW / "poem_emotion.parquet"
    if not _download_cached(
        "https://huggingface.co/datasets/asas-ai/Arabic-Poem-Emotion/resolve/main/"
        "data/train-00000-of-00001-daf205ecdebeb896.parquet",
        dest,
    ):
        return pd.DataFrame(columns=["text", "emotion", "source"])
    df = pd.read_parquet(dest)
    df["emotion"] = df["emotion"].map(POEM_MAP)
    df = df.dropna(subset=["emotion"])

    verses = []
    for _, r in df.iterrows():
        vs = (
            [v.strip() for v in str(r["verses"]).split("|") if v.strip()]
            if isinstance(r.get("verses"), str)
            else []
        )
        if not vs:
            vs = [str(r["poem"])]
        verses.append({"text": vs[0], "emotion": r["emotion"], "source": "poetry"})
    out = pd.DataFrame(verses)
    out = out.groupby("emotion", group_keys=False).apply(
        lambda g: g.sample(min(len(g), per_class), random_state=42)
    )
    return out


# ---------------------------------------------------------------------------
# Merge & save
# ---------------------------------------------------------------------------
def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = (
        df["text"]
        .astype(str)
        .str.replace(r"http\S+|www\.\S+", " ", regex=True)
        .str.replace(r"@\w+", " ", regex=True)
        .str.replace(r"#(\w+)", r"\1", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df = df[df["text"].str.len().between(4, 300)]
    df = df[df["text"].str.contains("[\u0600-\u06FF]", regex=True)]
    return df.drop_duplicates(subset="text")


def main() -> None:
    parts = [scrape_lama_texts(), load_hf_tweets(), load_poems()]
    full = pd.concat([p for p in parts if len(p)], ignore_index=True)
    full = normalize(full)
    full = full[full["emotion"].isin(EMOTIONS)]

    # cap each class so training is not dominated by the biggest source
    caps = {"anger": 9000, "joy": 9000, "sadness": 9000, "love": 7000,
            "fear": 5000, "neutral": 6000}
    kept = []
    for emo, g in full.groupby("emotion"):
        n = min(len(g), caps.get(emo, len(g)))
        kept.append(g.sample(n, random_state=42))
    full = pd.concat(kept, ignore_index=True).sample(frac=1, random_state=42)

    full.to_csv(OUT, index=False)
    print("\n=== final dataset ===")
    print(full["emotion"].value_counts())
    print(f"saved -> {OUT}  ({len(full)} rows)")


if __name__ == "__main__":
    main()
