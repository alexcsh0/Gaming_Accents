"""Draw the test sets and build one labelling sheet per annotator.

Design (agreed):
  * comments only
  * leagueoflegends, dota2, tf2, funny: 150 random + 150 pre-screened
    (the random half is drawn first, from the whole pool, so it is a true
    random sample; the pre-screened half comes from what is left)
  * jokes: every usable comment (296), no sampling
  * each item is labelled by two annotators: every community is cut into
    three chunks, and each chunk goes to a different pair

Outputs:
  data/samples/sample.csv          the frozen sample: id, community, half,
                                   chunk, annotators  (the key; annotators
                                   should not open it)
  labels/sheet_<annotator>.csv     shuffled sheet with empty label columns;
                                   no half/pre-screen info

Usage (repo root):
  python scripts/sample.py --annotators <name1> <name2> <name3>
Re-running with the same seed reproduces the same sample exactly.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN_DIR = Path("data/clean")
PRESCREEN_DIR = Path("data/prescreen")
SAMPLE_DIR = Path("data/samples")
LABEL_DIR = Path("labels")

SAMPLED = ["leagueoflegends", "dota2", "tf2", "funny"]
CENSUS = ["jokes"]
PER_HALF = 150
SEED = 419

LABEL_COLUMNS = ["funny", "ingroup", "unsure", "notes"]


def load_comments(name: str) -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DIR / f"{name}.csv")
    return df[df["kind"] == "comment"].reset_index(drop=True)


def draw(name: str, rng: np.random.Generator) -> pd.DataFrame:
    df = load_comments(name)
    scores = pd.read_csv(PRESCREEN_DIR / f"{name}.csv")
    df = df.merge(scores, on="id", how="left")

    # 1. random half from the whole pool
    rand_idx = rng.choice(len(df), size=PER_HALF, replace=False)
    random_half = df.iloc[rand_idx].assign(half="random")
    rest = df.drop(df.index[rand_idx])

    # 2. pre-screened half: flagged by the LLM or a laughter marker
    llm = rest["llm"].fillna(0) if "llm" in rest else 0
    flagged = rest[(llm == 1) | (rest["marker"] == 1)]
    if len(flagged) >= PER_HALF:
        pick = flagged.iloc[rng.choice(len(flagged), size=PER_HALF, replace=False)]
    else:
        # not enough flags: take all of them, top up at random from the rest
        others = rest.drop(flagged.index)
        extra = others.iloc[rng.choice(len(others), size=PER_HALF - len(flagged), replace=False)]
        pick = pd.concat([flagged, extra])
        print(f"  {name}: only {len(flagged)} flagged; topped up with {len(extra)} random")
    screened_half = pick.assign(half="prescreened")

    print(f"{name:<16} pool {len(df):>5}  flagged {len(flagged):>4}  "
          f"sampled {PER_HALF} random + {PER_HALF} prescreened")
    return pd.concat([random_half, screened_half])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotators", nargs=3, required=True,
                    help="three annotator names, e.g. --annotators brendon jose via")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    parts = [draw(name, rng) for name in SAMPLED]
    for name in CENSUS:
        df = load_comments(name).assign(half="census")
        print(f"{name:<16} all {len(df)} comments")
        parts.append(df)

    sample = pd.concat(parts, ignore_index=True)
    sample["community"] = sample["subreddit"].str.lower()

    # Cut each community into three chunks; each chunk goes to one pair
    pairs = list(combinations(args.annotators, 2))
    sample["chunk"] = -1
    for comm, idx in sample.groupby("community").groups.items():
        order = rng.permutation(np.array(idx))
        for k, part in enumerate(np.array_split(order, 3)):
            sample.loc[part, "chunk"] = k
    sample["annotators"] = sample["chunk"].map(lambda k: "+".join(pairs[k]))

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    key = sample[["id", "community", "half", "chunk", "annotators"]].sort_values(["community", "id"])
    key.to_csv(SAMPLE_DIR / "sample.csv", index=False)
    print(f"\nfrozen sample: {len(key)} items -> {SAMPLE_DIR / 'sample.csv'}")

    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    for person in args.annotators:
        mine = sample[sample["annotators"].str.split("+").map(lambda p: person in p)]
        sheet = mine[["id", "community", "text"]].sample(frac=1, random_state=args.seed)
        for col in LABEL_COLUMNS:
            sheet[col] = ""
        path = LABEL_DIR / f"sheet_{person}.csv"
        sheet.to_csv(path, index=False)
        print(f"  {person:<12}{len(sheet):>5} items -> {path}")


if __name__ == "__main__":
    main()
