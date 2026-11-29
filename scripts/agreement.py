"""Compare filled-in labelling sheets: kappa, disagreements, merged labels.

Works for the pilot (everyone labels the same items) and the main round
(only the 50 shared items per community are labelled by all three, so
kappa comes from those; every other item has one label).

Usage (repo root):
  python scripts/agreement.py pilot     # reads labels/pilot_*.csv
  python scripts/agreement.py main      # reads labels/sheet_*.csv

Outputs in labels/:
  <round>_disagreements.csv   every item where two annotators differ
  <round>_merged.csv          one row per item and pair, both labels side by side
                              (on shared items the majority of three decides)
"""

import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

LABEL_DIR = Path("labels")
PREFIX = {"pilot": "pilot_", "main": "sheet_"}
QUESTIONS = ["funny", "ingroup"]


def load(round_name: str) -> pd.DataFrame:
    prefix = PREFIX[round_name]
    frames = []
    for path in sorted(LABEL_DIR.glob(f"{prefix}*.csv")):
        person = path.stem[len(prefix):]
        df = pd.read_csv(path, dtype={"notes": str})
        df["annotator"] = person
        frames.append(df)
    if len(frames) < 2:
        sys.exit(f"Need at least two {prefix}*.csv sheets in {LABEL_DIR}/")
    return pd.concat(frames, ignore_index=True)


def check(df: pd.DataFrame) -> pd.DataFrame:
    df["notes"] = df["notes"].fillna("")
    skipped = df["notes"].str.strip().str.lower().str.startswith("skip")
    for q in QUESTIONS:
        bad = ~skipped & ~df[q].isin([0, 1])
        if bad.any():
            print(f"WARNING: {bad.sum()} rows with {q} not 0/1 (blank or typo), ignored:")
            for person, n in df[bad].groupby("annotator").size().items():
                print(f"    {person}: {n}")
    valid = ~skipped & df["funny"].isin([0, 1]) & df["ingroup"].isin([0, 1])
    print(f"skipped by someone: {df[skipped]['id'].nunique()} items")
    return df[valid].astype({"funny": int, "ingroup": int})


def kappa(a, b) -> str:
    if len(a) < 2:
        return "  n/a"
    if len(set(a) | set(b)) == 1:      # everyone gave one label: kappa undefined
        return "  n/a"
    return f"{cohen_kappa_score(a, b):5.2f}"


def main():
    round_name = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    df = check(load(round_name))
    people = sorted(df["annotator"].unique())

    merged_rows, disagreements = [], []
    print(f"\n{'pair':<26}{'items':>6}  " + "  ".join(f"{q:>7}" for q in QUESTIONS))
    for a, b in combinations(people, 2):
        A = df[df["annotator"] == a].set_index("id")
        B = df[df["annotator"] == b].set_index("id")
        both = A.join(B, lsuffix="_1", rsuffix="_2", how="inner")
        if both.empty:
            continue
        scores = [kappa(both[f"{q}_1"], both[f"{q}_2"]) for q in QUESTIONS]
        print(f"{a + ' + ' + b:<26}{len(both):>6}  " + "  ".join(f"{s:>7}" for s in scores))

        both = both.reset_index()
        both["community"] = both["community_1"]
        both["text"] = both["text_1"]
        both["annotator_1"], both["annotator_2"] = a, b
        for q in QUESTIONS:
            both[f"{q}_agree"] = both[f"{q}_1"] == both[f"{q}_2"]
        cols = (["id", "community", "text", "annotator_1", "annotator_2"]
                + [f"{q}_{i}" for q in QUESTIONS for i in (1, 2)]
                + [f"{q}_agree" for q in QUESTIONS]
                + ["unsure_1", "unsure_2", "notes_1", "notes_2"])
        merged_rows.append(both[cols])
        disagreements.append(both[~(both["funny_agree"] & both["ingroup_agree"])][cols])

    if not merged_rows:
        sys.exit("No item was labelled by two people yet.")
    merged = pd.concat(merged_rows, ignore_index=True)
    disagree = pd.concat(disagreements, ignore_index=True).sort_values(["community", "id"])

    # Per-community kappa, pooling all pairs
    print(f"\n{'community':<26}{'items':>6}  " + "  ".join(f"{q:>7}" for q in QUESTIONS)
          + "   agreed funny")
    for comm, g in merged.groupby("community"):
        scores = [kappa(g[f"{q}_1"], g[f"{q}_2"]) for q in QUESTIONS]
        agreed_funny = ((g["funny_1"] == 1) & g["funny_agree"]).sum()
        print(f"{comm:<26}{len(g):>6}  " + "  ".join(f"{s:>7}" for s in scores)
              + f"   {agreed_funny:>6}")
    scores = [kappa(merged[f"{q}_1"], merged[f"{q}_2"]) for q in QUESTIONS]
    print(f"{'ALL':<26}{len(merged):>6}  " + "  ".join(f"{s:>7}" for s in scores))

    merged.to_csv(LABEL_DIR / f"{round_name}_merged.csv", index=False)
    disagree.to_csv(LABEL_DIR / f"{round_name}_disagreements.csv", index=False)
    print(f"\n{len(disagree)} disagreements -> {LABEL_DIR / f'{round_name}_disagreements.csv'}")
    print(f"merged labels -> {LABEL_DIR / f'{round_name}_merged.csv'}")


if __name__ == "__main__":
    main()