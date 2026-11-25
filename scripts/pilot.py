"""Build the 50-item pilot: the same comments for every annotator.

The pilot items are drawn from the cleaned pool but never from the main
sample, so discussing them can't shape the main labels.
  * leagueoflegends, dota2, tf2, funny: 5 pre-screen-flagged + 5 random
  * jokes: 10 r/Jokes posts. All 296 r/Jokes comments are in the main
    sample, so the only unused r/Jokes items are its posts

Outputs:
  data/samples/pilot.csv        key: id, community, half
  labels/pilot_<name>.csv       identical shuffled sheet for each annotator

Usage (repo root):
  python scripts/pilot.py --annotators <name1> <name2> <name3>
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN_DIR = Path("data/clean")
PRESCREEN_DIR = Path("data/prescreen")
SAMPLE_DIR = Path("data/samples")
LABEL_DIR = Path("labels")

SCREENED = ["leagueoflegends", "dota2", "tf2", "funny"]
PER_HALF = 5
SEED = 4190
LABEL_COLUMNS = ["funny", "ingroup", "unsure", "notes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotators", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    main_ids = set(pd.read_csv(SAMPLE_DIR / "sample.csv")["id"])
    parts = []

    for name in SCREENED:
        df = pd.read_csv(CLEAN_DIR / f"{name}.csv")
        df = df[(df["kind"] == "comment") & ~df["id"].isin(main_ids)]
        df = df.merge(pd.read_csv(PRESCREEN_DIR / f"{name}.csv"), on="id", how="left")
        flagged = (df["llm"].fillna(0) == 1) | (df["marker"] == 1)

        n_flag = min(PER_HALF, int(flagged.sum()))
        f_pick = df[flagged].sample(n_flag, random_state=rng.integers(1 << 31))
        rest = df.drop(f_pick.index)
        r_pick = rest.sample(2 * PER_HALF - n_flag, random_state=rng.integers(1 << 31))
        if n_flag < PER_HALF:
            print(f"  {name}: only {n_flag} flagged comments left; topped up at random")
        parts += [f_pick.assign(half="prescreened"), r_pick.assign(half="random")]
        print(f"{name:<16} {len(df):>5} unused comments -> {n_flag} flagged + {len(r_pick)} random")

    # Every r/Jokes comment is in the main sample, so its pilot items are
    # r/Jokes posts of comment length (6-35 words) instead.
    jokes = pd.read_csv(CLEAN_DIR / "jokes.csv")
    jokes = jokes[~jokes["id"].isin(main_ids)]
    j_pick = jokes.sample(min(10, len(jokes)), random_state=rng.integers(1 << 31))
    parts.append(j_pick.assign(half="posts"))
    print(f"{'jokes':<16} {len(jokes):>5} unused items (posts) -> {len(j_pick)}")

    pilot = pd.concat(parts, ignore_index=True)
    pilot["community"] = pilot["subreddit"].str.lower()
    pilot = pilot.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    pilot[["id", "community", "half"]].to_csv(SAMPLE_DIR / "pilot.csv", index=False)

    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    sheet = pilot[["id", "community", "text"]].copy()
    for col in LABEL_COLUMNS:
        sheet[col] = ""
    for person in args.annotators:
        sheet.to_csv(LABEL_DIR / f"pilot_{person}.csv", index=False)
        print(f"  {person:<12}{len(sheet):>4} items -> {LABEL_DIR / f'pilot_{person}.csv'}")


if __name__ == "__main__":
    main()