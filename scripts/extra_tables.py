"""Tables for numbers the report quotes that no other results table holds.

Reads committed files only (no network, no model runs). Usage (repo root):
  python scripts/extra_tables.py

1. agreement_pilot      Cohen's kappa per annotator pair and Fleiss' kappa on the
                        50 pilot items, for funny and ingroup.
2. cleaning_counts      Items left after each cleaning step, per community.
3. thinc_indomain       THInC on the HaHackathon test set: ensemble and per-theory
                        F1, normalised-text vs original-format model.
4. thinc_shift          Per theory and test set: how far the theory's top features
                        move from HaHackathon, and how its mean probability moves.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agreement import check, fleiss, kappa, load, three_way  # noqa: E402
from report import write_table  # noqa: E402

RESULTS = Path("results")
THEORIES = ["incongruity", "surprise", "superiority", "relief"]
SETS = ["leagueoflegends", "dota2", "tf2", "jokes", "funny"]
NAMES = {"leagueoflegends": "r/leagueoflegends", "dota2": "r/DotA2", "tf2": "r/tf2",
         "jokes": "r/Jokes", "funny": "r/funny"}


def agreement_pilot() -> None:
    raw = load("pilot")
    df = check(raw[~raw["annotator"].isin(["merged", "disagreements"])].copy())  # skip agreement.py outputs
    rows = []
    for a, b in combinations(sorted(df["annotator"].unique()), 2):
        both = (df[df["annotator"] == a].set_index("id")
                .join(df[df["annotator"] == b].set_index("id"), lsuffix="_1", rsuffix="_2",
                      how="inner"))
        rows.append({"raters": f"{a} + {b}", "items": len(both),
                     **{f"kappa_{q}": float(kappa(both[f"{q}_1"], both[f"{q}_2"]))
                        for q in ("funny", "ingroup")}})
    f_w, i_w = three_way(df, "funny"), three_way(df, "ingroup")
    rows.append({"raters": "Fleiss (all three)", "items": len(f_w),
                 "kappa_funny": round(fleiss(f_w), 2), "kappa_ingroup": round(fleiss(i_w), 2)})
    write_table(pd.DataFrame(rows), RESULTS / "agreement_pilot", "Pilot agreement",
                "Cohen's kappa per annotator pair and Fleiss' kappa over all three, on the 50 "
                "pilot items every annotator labelled. Two decimals, as printed by agreement.py.")


def cleaning_counts() -> None:
    df = pd.read_csv("data/clean/cleaning_counts.csv").rename(columns=NAMES)
    df["step"] = df["step"].replace({
        "rows": "Raw rows",
        "unique ids": "Unique ids",
        "unique texts": "Unique texts",
        "after deleted/bot/link filter": "After removing deleted, bot and link-only items",
        "6-35 words": "6 to 35 words",
        "comments (kind = comment)": "Comments only (no post titles)",
    })
    stem = RESULTS / "cleaning_counts"
    shown = df.copy()
    for c in NAMES.values():
        shown[c] = shown[c].map("{:,}".format)
    write_table(shown, stem, "Cleaning: items left after each step",
                "Source: data/clean/cleaning_counts.csv (written by scripts/clean.py).")
    df.to_csv(stem.with_suffix(".csv"), index=False)   # keep the CSV numeric


def thinc_indomain() -> None:
    rows = []
    for variant, label in (("normalized", "Normalised text"), ("original", "Original format")):
        r = json.loads((RESULTS / f"thinc_b2_{variant}.json").read_text())
        e = r["ensemble"]
        rows.append({"model": label, "ensemble_f1": e["f1"], "precision": e["precision"],
                     "recall": e["recall"],
                     **{f"{t}_f1": r["theories"][t]["f1"] for t in THEORIES}})
    b1 = json.loads((RESULTS / "thinc_b1_report.json").read_text())
    per = b1["feature_columns_per_theory"]
    note = (f"HaHackathon test set (n = {r['n_test']}), threshold 0.5. The THInC paper reports "
            f"an ensemble F1 of {r['paper_reference_ensemble_f1']:.3f}. Feasibility check: "
            f"{'passed' if b1['passed'] else 'failed'} on {b1['items']} gaming comments, with "
            f"{b1['n_feature_columns']} feature columns ("
            + ", ".join(f"{per[t]} {t}" for t in THEORIES)
            + f"){', Llama-2 features skipped' if b1['llama_skipped'] else ''}.")
    write_table(pd.DataFrame(rows).round(3), RESULTS / "thinc_indomain",
                "THInC on the HaHackathon test set", note)


def thinc_shift() -> None:
    summary = json.loads((RESULTS / "thinc_feature_shift_summary.json").read_text())
    probs = pd.read_csv(RESULTS / "thinc_theory_score_shift.csv").set_index(["theory", "set"])
    rows = []
    for t in THEORIES:
        for s in SETS:
            p = probs.loc[(t, s)]
            rows.append({"theory": t, "testset": s,
                         "mean_abs_smd": summary[t]["mean_abs_smd_by_set"][s],
                         "share_ci_excl_0": summary[t]["share_of_top_features_with_ci_excluding_0"][s],
                         "mean_prob": p["mean_prob"], "mean_prob_haha": p["mean_prob_haha"],
                         "prob_diff": p["diff"], "ci_low": p["ci_low"], "ci_high": p["ci_high"]})
    note = (f"Top {summary['top_k']} features per theory by importance. mean_abs_smd: mean "
            "absolute standardised mean difference of those features vs HaHackathon; "
            "share_ci_excl_0: share of them whose CI excludes 0. prob_diff: the theory's mean "
            f"probability on the set minus on HaHackathon, with a 95% CI. Notes: {summary['note']}.")
    write_table(pd.DataFrame(rows).round(3), RESULTS / "thinc_shift",
                "THInC feature and theory-score shift vs HaHackathon", note)


if __name__ == "__main__":
    agreement_pilot()
    cleaning_counts()
    thinc_indomain()
    thinc_shift()
    print("wrote results/{agreement_pilot,cleaning_counts,thinc_indomain,"
          "thinc_shift}.{csv,md}")
