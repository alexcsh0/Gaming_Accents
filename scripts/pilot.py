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

Re-pilot (only if pilot kappa on funny is below 0.6): 30 NEW items, never
from the main sample, the first pilot or an earlier re-pilot.
  python scripts/pilot.py --repilot --annotators <name1> <name2> <name3>
  -> data/samples/repilot.csv and labels/repilot_<name>.csv
     (then: python scripts/agreement.py repilot)
Add --out-dir <dir> to write somewhere else (e.g. a throwaway test run).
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
REPILOT_SEED = 4191
REPILOT_PER_HALF = 3       # 3 + 3 per screened community, 6 r/Jokes -> 30 items
LABEL_COLUMNS = ["funny", "ingroup", "unsure", "notes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotators", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--repilot", action="store_true",
                    help="build a 30-item re-pilot of unused items instead of the pilot")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write the key and sheets here instead of data/samples and labels")
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else (REPILOT_SEED if args.repilot else SEED)
    rng = np.random.default_rng(seed)
    per_half = REPILOT_PER_HALF if args.repilot else PER_HALF
    stem = "repilot" if args.repilot else "pilot"
    key_dir = args.out_dir or SAMPLE_DIR
    sheet_dir = args.out_dir or LABEL_DIR

    # Items already used: the main sample, and (for a re-pilot) the pilot
    # and any earlier re-pilot, so no comment is ever labelled twice.
    used = set(pd.read_csv(SAMPLE_DIR / "sample.csv")["id"])
    if args.repilot:
        for prev in ["pilot.csv", "repilot.csv"]:
            if (SAMPLE_DIR / prev).exists():
                used |= set(pd.read_csv(SAMPLE_DIR / prev)["id"])
        if (key_dir / "repilot.csv").exists() and key_dir == SAMPLE_DIR:
            print("NOTE: a re-pilot already exists; this one excludes its items too and "
                  "overwrites the files. Rename the old ones first if you need to keep them.")
    main_ids = used
    parts = []

    for name in SCREENED:
        df = pd.read_csv(CLEAN_DIR / f"{name}.csv")
        df = df[(df["kind"] == "comment") & ~df["id"].isin(main_ids)]
        df = df.merge(pd.read_csv(PRESCREEN_DIR / f"{name}.csv"), on="id", how="left")
        flagged = (df["llm"].fillna(0) == 1) | (df["marker"] == 1)

        n_flag = min(per_half, int(flagged.sum()))
        f_pick = df[flagged].sample(n_flag, random_state=rng.integers(1 << 31))
        rest = df.drop(f_pick.index)
        r_pick = rest.sample(2 * per_half - n_flag, random_state=rng.integers(1 << 31))
        if n_flag < per_half:
            print(f"  {name}: only {n_flag} flagged comments left; topped up at random")
        parts += [f_pick.assign(half="prescreened"), r_pick.assign(half="random")]
        print(f"{name:<16} {len(df):>5} unused comments -> {n_flag} flagged + {len(r_pick)} random")

    # Every r/Jokes comment is in the main sample, so its pilot items are
    # r/Jokes posts of comment length (6-35 words) instead.
    jokes = pd.read_csv(CLEAN_DIR / "jokes.csv")
    jokes = jokes[~jokes["id"].isin(main_ids)]
    j_pick = jokes.sample(min(2 * per_half, len(jokes)), random_state=rng.integers(1 << 31))
    parts.append(j_pick.assign(half="posts"))
    print(f"{'jokes':<16} {len(jokes):>5} unused items (posts) -> {len(j_pick)}")

    pilot = pd.concat(parts, ignore_index=True)
    pilot["community"] = pilot["subreddit"].str.lower()
    pilot = pilot.sample(frac=1, random_state=seed).reset_index(drop=True)
    assert not pilot["id"].isin(used).any(), "picked an item that is already used"
    assert not pilot["id"].duplicated().any()

    key_dir.mkdir(parents=True, exist_ok=True)
    pilot[["id", "community", "half"]].to_csv(key_dir / f"{stem}.csv", index=False)
    print(f"key -> {key_dir / f'{stem}.csv'} ({len(pilot)} items)")

    sheet_dir.mkdir(parents=True, exist_ok=True)
    sheet = pilot[["id", "community", "text"]].copy()
    for col in LABEL_COLUMNS:
        sheet[col] = ""
    for person in args.annotators:
        out = sheet_dir / f"{stem}_{person}.csv"
        sheet.to_csv(out, index=False)
        print(f"  {person:<12}{len(sheet):>4} items -> {out}")


if __name__ == "__main__":
    main()
