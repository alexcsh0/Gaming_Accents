"""Put HaHackathon into the same stripped format as the 2016 Reddit text.

The Reddit dump was lowercased, tokenised Treebank-style and had its
punctuation removed, so "Don't" became "do nt", "I'm" became "i m" and
"r/shurima" became "rshurima". This script applies the same steps to
HaHackathon so that training and test text look alike.

Input:  data/raw/SemEval-2021/{train,dev,gold-test-27446}.csv
Output: data/clean/hahackathon_{train,dev,test}.csv
        (id, text = normalised, text_original, is_humor)

Import `normalize` from here for any new text later (e.g. jargon glosses),
so every input to the detectors goes through the same function.

Run from the repo root:  python scripts/normalize.py
"""

import html
import re
import unicodedata
from pathlib import Path

import pandas as pd
from nltk.tokenize import NLTKWordTokenizer  # no data download needed

RAW_DIR = Path("data/raw/SemEval-2021")
OUT_DIR = Path("data/clean")

SPLITS = {
    "train": "train.csv",
    "dev": "dev.csv",
    "test": "gold-test-27446.csv",
}

_tokenizer = NLTKWordTokenizer()
_NON_WORD = re.compile(r"[^a-z0-9_]")  # the Reddit text keeps underscores


def normalize(text: str) -> str:
    """Lowercase, Treebank-tokenise, strip punctuation inside tokens."""
    text = html.unescape(str(text))                      # &gt; -> >
    text = unicodedata.normalize("NFKD", text)           # café -> cafe + accent
    text = text.encode("ascii", "ignore").decode()       # drop accents, emoji, …
    text = text.lower().replace(":", " ")                # "0:38" -> "0 38"
    tokens = (_NON_WORD.sub("", t) for t in _tokenizer.tokenize(text))
    return " ".join(t for t in tokens if t)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, filename in SPLITS.items():
        df = pd.read_csv(RAW_DIR / filename)
        out = pd.DataFrame({
            "id": df["id"],
            "text": df["text"].map(normalize),
            "text_original": df["text"],
            "is_humor": df["is_humor"],
        })
        empty = (out["text"] == "").sum()
        path = OUT_DIR / f"hahackathon_{split}.csv"
        out.to_csv(path, index=False)
        print(f"{split:<6}{len(out):>6} rows  {out['is_humor'].mean():.1%} humorous"
              f"  {empty} empty  -> {path}")

    print("\nexamples:")
    for _, r in out.head(3).iterrows():
        print(f"  {r['text_original']}\n  -> {r['text']}\n")


if __name__ == "__main__":
    main()
