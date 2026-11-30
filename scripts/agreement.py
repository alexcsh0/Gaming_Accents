"""Compare filled-in labelling sheets: kappa, disagreements, merged labels.

Works for the pilot (everyone labels the same items) and the main round
(only the 50 shared items per community are labelled by all three, so
kappa comes from those; every other item has one label).

Usage (repo root):
  python scripts/agreement.py pilot     # reads labels/pilot_*.csv
  python scripts/agreement.py repilot   # reads labels/repilot_*.csv
  python scripts/agreement.py main      # reads labels/sheet_*.csv

Outputs in labels/:
  <round>_disagreements.csv   every item where two annotators differ
  <round>_merged.csv          one row per item and pair, both labels side by side
                              (on shared items the majority of three decides)
Also, for every round: Fleiss' kappa on the items all three labelled.
For the main round (task A4):
  results/agreement_main.csv and .md   per community: Fleiss' kappa on the
                              shared items, items, skipped, unsure share,
                              humorous items in the gold set, and the
                              proposal targets (kappa >= 0.6, >= 60 humorous)
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finalize import adjudicate, is_skip, load_sheets, validate  # noqa: E402
from report import write_table  # noqa: E402

LABEL_DIR = Path("labels")
RESULTS_DIR = Path("results")
KAPPA_TARGET = 0.6
HUMOROUS_TARGET = 60
PREFIX = {"pilot": "pilot_", "repilot": "repilot_", "main": "sheet_"}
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


def fleiss(labels: pd.DataFrame) -> float:
    """Fleiss' kappa. labels: one row per item, one column per rater, values 0/1."""
    x = labels.to_numpy()
    n_items, n_raters = x.shape
    if n_items < 2 or n_raters < 2:
        return float("nan")
    ones = x.sum(axis=1)
    counts = np.stack([n_raters - ones, ones], axis=1)          # items x categories
    p_item = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = p_item.mean()
    p_cat = counts.sum(axis=0) / (n_items * n_raters)
    p_e = (p_cat ** 2).sum()
    if p_e == 1:
        return float("nan")
    return float((p_bar - p_e) / (1 - p_e))


def three_way(df: pd.DataFrame, q: str) -> pd.DataFrame:
    """Items labelled (validly) by every annotator: rows = items, cols = annotators."""
    wide = df.pivot_table(index="id", columns="annotator", values=q)
    return wide.dropna().astype(int)


def fmt(x: float) -> str:
    return "  n/a" if x != x else f"{x:5.2f}"


def main_report(df: pd.DataFrame):
    """Task A4: per-community agreement table for the main round."""
    sample = pd.read_csv("data/samples/sample.csv")
    sheets = load_sheets(LABEL_DIR, PREFIX["main"])
    problems = validate(sheets, sample)
    if problems:
        print(f"\nWARNING: {len(problems)} sheet problem(s); the humorous counts below "
              "leave those items out. Run scripts/finalize.py --check for the list.")
        bad_ids = set(sheets.loc[~is_skip(sheets["notes"]) & ~(
            sheets["funny"].isin(["0", "1"]) & sheets["ingroup"].isin(["0", "1"])), "id"])
        gold = adjudicate(sheets[~sheets["id"].isin(bad_ids)], sample)
    else:
        gold = adjudicate(sheets, sample)

    skipped_ids = set(sheets.loc[is_skip(sheets["notes"]), "id"])
    unsure_ids = set(sheets.loc[sheets["unsure"].str.strip().isin(["1", "1.0"]), "id"])
    rows = []
    for comm, s in sample.groupby("community"):
        ids = set(s["id"])
        d = df[df["id"].isin(ids)]
        f_w, i_w = three_way(d, "funny"), three_way(d, "ingroup")
        g = gold[gold["community"] == comm]
        k_f, k_i = fleiss(f_w), fleiss(i_w)
        rows.append({
            "community": comm,
            "items": len(ids),
            "shared_items": len(f_w),
            "skipped": len(ids & skipped_ids),
            "unsure_share": round(len(ids & unsure_ids) / len(ids), 3),
            "kappa_funny": round(k_f, 3),
            "kappa_ingroup": round(k_i, 3),
            "gold_items": len(g),
            "humorous": int(g["funny"].sum()),
            "humorous_random_half": (int(g.loc[g["half"] == "random", "funny"].sum())
                                     if (s["half"] == "random").any() else float("nan")),
            "meets_kappa": bool(k_f >= KAPPA_TARGET),
            "meets_humorous": bool(g["funny"].sum() >= HUMOROUS_TARGET),
        })
    table = pd.DataFrame(rows)
    f_all, i_all = three_way(df, "funny"), three_way(df, "ingroup")
    table.loc[len(table)] = {
        "community": "ALL", "items": int(table["items"].sum()),
        "shared_items": len(f_all), "skipped": int(table["skipped"].sum()),
        "unsure_share": round(len(set(sample["id"]) & unsure_ids) / len(sample), 3),
        "kappa_funny": round(fleiss(f_all), 3), "kappa_ingroup": round(fleiss(i_all), 3),
        "gold_items": len(gold), "humorous": int(gold["funny"].sum()),
        "humorous_random_half": int(gold.loc[gold["half"] == "random", "funny"].sum()),
        "meets_kappa": bool(fleiss(f_all) >= KAPPA_TARGET), "meets_humorous": True,
    }
    note = ("Fleiss' kappa on the items all three annotators labelled (50 per community). "
            f"Targets from the proposal: kappa on funny >= {KAPPA_TARGET}, "
            f">= {HUMOROUS_TARGET} humorous items per community.")
    if problems:
        note += f" PROVISIONAL: {len(problems)} sheet problem(s) still open."
    write_table(table, RESULTS_DIR / "agreement_main", "Main-round agreement", note)

    print("\nmain round, per community (Fleiss' kappa on shared items)")
    print(table.to_string(index=False))
    misses = table[(table["community"] != "ALL")
                   & ~(table["meets_kappa"] & table["meets_humorous"])]
    for _, r in misses.iterrows():
        why = []
        if not r["meets_kappa"]:
            why.append(f"kappa on funny {r['kappa_funny']:.2f} < {KAPPA_TARGET}")
        if not r["meets_humorous"]:
            why.append(f"{r['humorous']} humorous items < {HUMOROUS_TARGET}")
        print(f"MISSES TARGET: {r['community']}: " + "; ".join(why))
    print(f"-> {RESULTS_DIR / 'agreement_main.csv'} (+ .md)")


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

    # Fleiss' kappa on items every annotator labelled
    if df["annotator"].nunique() >= 3:
        f_w, i_w = three_way(df, "funny"), three_way(df, "ingroup")
        print(f"{'Fleiss (all raters)':<26}{len(f_w):>6}  {fmt(fleiss(f_w)):>7}  {fmt(fleiss(i_w)):>7}")

    merged.to_csv(LABEL_DIR / f"{round_name}_merged.csv", index=False)
    disagree.to_csv(LABEL_DIR / f"{round_name}_disagreements.csv", index=False)
    print(f"\n{len(disagree)} disagreements -> {LABEL_DIR / f'{round_name}_disagreements.csv'}")
    print(f"merged labels -> {LABEL_DIR / f'{round_name}_merged.csv'}")

    if round_name == "main":
        main_report(df)


if __name__ == "__main__":
    main()