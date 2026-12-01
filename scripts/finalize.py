"""Adjudicate the main-round labels and freeze the gold test set (task A5).

Rules (TASKS.md, D3):
  * an item is dropped if anyone marked it `skip`
  * shared items (labelled by all three) take the majority of three
  * every other item takes its one label
  * unsure = 1 if any annotator ticked it
  * n_labels = number of annotators who labelled the item

The script refuses to write anything while a sheet has a blank or invalid
label, a missing or extra row, or a text that differs from the other sheets.

Output:
  data/final/testset.csv
    id, community, half, text, funny, ingroup, unsure, n_labels

Usage (repo root):
  python scripts/finalize.py
  python scripts/finalize.py --check     # only validate, write nothing
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

SAMPLE = Path("data/samples/sample.csv")
LABEL_DIR = Path("labels")
OUT = Path("data/final/testset.csv")
QUESTIONS = ["funny", "ingroup"]
COLUMNS = ["id", "community", "half", "text", "funny", "ingroup", "unsure", "n_labels"]


def is_skip(notes: pd.Series) -> pd.Series:
    return notes.fillna("").astype(str).str.strip().str.lower().str.startswith("skip")


def load_sheets(label_dir: Path = LABEL_DIR, prefix: str = "sheet_") -> pd.DataFrame:
    frames = []
    for path in sorted(label_dir.glob(f"{prefix}*.csv")):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df["annotator"] = path.stem[len(prefix):]
        df["row"] = df.index + 2          # spreadsheet line number (header is line 1)
        frames.append(df)
    if not frames:
        sys.exit(f"No {prefix}*.csv sheets in {label_dir}/")
    return pd.concat(frames, ignore_index=True)


def validate(sheets: pd.DataFrame, sample: pd.DataFrame) -> list:
    """Return a list of problems (empty list = ready to freeze)."""
    problems = []
    skipped = is_skip(sheets["notes"])
    for q in QUESTIONS:
        bad = ~skipped & ~sheets[q].str.strip().isin(["0", "1"])
        for _, r in sheets[bad].iterrows():
            problems.append(f"{r['annotator']}: line {r['row']} ({r['id']}, {r['community']}) "
                            f"{q} = {r[q]!r}, must be 0 or 1 (or write skip in notes)")
    both_given = skipped & (sheets["funny"].str.strip() != "")
    for _, r in sheets[both_given].iterrows():
        problems.append(f"{r['annotator']}: line {r['row']} ({r['id']}) is marked skip "
                        f"but has labels; leave them blank")

    # Every annotator has exactly the rows sample.csv assigns to them
    for person, g in sheets.groupby("annotator"):
        expected = set(sample.loc[sample["annotators"].str.split("+").apply(
            lambda xs: person in xs), "id"])
        got = list(g["id"])
        dup = sorted({i for i in got if got.count(i) > 1})
        missing, extra = sorted(expected - set(got)), sorted(set(got) - expected)
        if dup:
            problems.append(f"{person}: duplicated rows {dup}")
        if missing:
            problems.append(f"{person}: rows missing from the sheet {missing}")
        if extra:
            problems.append(f"{person}: rows that are not assigned to them {extra}")

    # Texts must be identical across sheets (nobody edited a text cell)
    n_texts = sheets.groupby("id")["text"].nunique()
    for i in n_texts[n_texts > 1].index:
        problems.append(f"{i}: text differs between sheets")
    return problems


def adjudicate(sheets: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """One row per non-skipped sampled item. Assumes validate() passed."""
    df = sheets.copy()
    df["skip"] = is_skip(df["notes"])
    df["unsure"] = df["unsure"].str.strip().isin(["1", "1.0"]).astype(int)
    rows = []
    for item_id, g in df.groupby("id", sort=False):
        if g["skip"].any():
            continue
        votes = g[QUESTIONS].astype(int)
        n = len(g)
        # n is 1 or 3, so a strict majority always exists
        label = {q: int(votes[q].sum() * 2 > n) for q in QUESTIONS}
        rows.append({"id": item_id, "text": g["text"].iloc[0], **label,
                     "unsure": int(g["unsure"].max()), "n_labels": n})
    gold = pd.DataFrame(rows)
    gold = sample[["id", "community", "half"]].merge(gold, on="id", how="inner")
    return gold[COLUMNS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="validate only")
    args = ap.parse_args()

    sample = pd.read_csv(SAMPLE)
    sheets = load_sheets()
    problems = validate(sheets, sample)
    if problems:
        print(f"NOT READY: {len(problems)} problem(s). Fix these in the sheets, then re-run:")
        for p in problems:
            print("  -", p)
        sys.exit(1)

    gold = adjudicate(sheets, sample)
    n_skipped = sample["id"].nunique() - len(gold)
    print(f"{len(gold)} items ({n_skipped} skipped)")
    summary = gold.groupby("community").agg(
        items=("id", "size"), humorous=("funny", "sum"), ingroup=("ingroup", "sum"),
        unsure=("unsure", "sum"), shared=("n_labels", lambda s: int((s == 3).sum())))
    print(summary.to_string())
    if args.check:
        print("\n--check: all sheets valid; nothing written.")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    gold.to_csv(OUT, index=False)
    print(f"\ngold test set -> {OUT}")


if __name__ == "__main__":
    main()
