"""Extra tables for the baselines and accent analysis (tasks C4, C5), on top of evaluate.py.

F1 on the humorous class depends on how often items are humorous, and that
rate differs a lot between our test sets (61% on HaHackathon, 35% on the
gaming sets, 25% in their random halves). So next to F1 these tables report
MCC, balanced accuracy, TPR and FPR, which depend much less on the base rate,
and AUC for the two detectors that output a probability.

1. gap_mcc        Every detector and test set: F1, MCC with a 95% CI, balanced
                  accuracy, AUC, and the F1 the detector would get at this base
                  rate if it kept its HaHackathon TPR and FPR.
2. gap_diffs      Gaming (pooled) minus each control, in F1 and MCC; and the
                  pooled gaming gap from HaHackathon compared between detectors.
3. ingroup_rates  In-group vs non-in-group gaming comments, for all items and
                  for the random and pre-screened halves separately.
4. ingroup_diffs  In-group minus non-in-group differences (F1, MCC, TPR, FPR)
                  with 95% CIs, for the same three item sets.
5. gloss_did      Gloss gain on in-group comments minus gloss gain on
                  non-in-group comments (difference in differences), on all
                  gaming comments and on glossed comments only.
6. gloss_flips    The predictions the gloss changed on glossed comments: how
                  many were right, and how the F1 change compares with changing
                  the same number of predictions at random.
7. gloss_effects  Share predicted funny, precision and recall with plain vs
                  glossed text, by in-group status and whether a gloss exists.
                  Comments with an empty gloss were sent with identical text,
                  so a change there is run-to-run noise.
8. human_f1       Annotator pairs vs detectors on the 250 shared items, per
                  community. Pairwise F1 between two label sets is symmetric
                  (2|A and B| / (|A| + |B|)), so no annotator is treated as gold.
9. human_compare  Pooled gaming shared items: each detector against each
                  annotator in turn (the like-for-like comparison with annotator
                  pairs), its lead over the pairs with a CI, and its error rate
                  on items all three annotators agreed on vs split items.
10. error_pool    Gaming comments all three detectors got wrong on plain text.

Bootstrap: 10,000 resamples, items resampled within each community. Two
groups (two test sets, or in-group vs not) are resampled independently;
two conditions or detectors on the same items use the same resampled items.

Inputs:  data/final/testset.csv, data/clean/hahackathon_test.csv,
         labels/sheet_*.csv, data/gloss/glosses.csv, predictions/{thinc,roberta,llm}.csv
Outputs: results/<table>.{csv,md} for tables 1-9, results/error_pool.csv

Usage (repo root):
  python scripts/accent.py
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (DETECTORS, GAMING, HH, POOLED, REDDIT,  # noqa: E402
                      all_joke_f1, ci, f1, load_gold, rng_for)
from report import write_table  # noqa: E402

TESTSET = Path("data/final/testset.csv")
HH_PATH = Path("data/clean/hahackathon_test.csv")
LABEL_DIR = Path("labels")
GLOSS_PATH = Path("data/gloss/glosses.csv")
PRED_DIR = Path("predictions")
OUT_DIR = Path("results")

N_BOOT = 10_000
HALVES = {"all": None, "random": "random", "prescreened": "prescreened"}
SCORED = ["thinc", "roberta"]     # detectors with a probability score (AUC)


# ---------------------------------------------------------------- metrics

def rates(y, p) -> dict:
    """F1, MCC, TPR, FPR and balanced accuracy, for one set of labels or many.

    y and p are bool arrays of shape (n,) or (draws, n); every statistic has
    the shape of y without its last axis. Undefined values (no positives, or
    an MCC denominator of 0) are returned as 0.
    """
    tp = np.sum(y & p, axis=-1).astype(float)
    fp = np.sum(~y & p, axis=-1).astype(float)
    fn = np.sum(y & ~p, axis=-1).astype(float)
    tn = np.sum(~y & ~p, axis=-1).astype(float)

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    tpr, fpr = div(tp, tp + fn), div(fp, fp + tn)
    return {"f1": div(2 * tp, 2 * tp + fp + fn),
            "mcc": div(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
            "tpr": tpr, "fpr": fpr, "bal_acc": (tpr + 1 - fpr) / 2}


def resample(strata, rng) -> np.ndarray:
    """Bootstrap indices (N_BOOT, n), resampled within each stratum.

    strata: one array of row positions per stratum (e.g. per community).
    """
    return np.concatenate([s[rng.integers(0, len(s), (N_BOOT, len(s)))] for s in strata], axis=1)


def community_strata(df: pd.DataFrame) -> list:
    return [np.flatnonzero(df["community"].values == c) for c in df["community"].unique()]


def auc(y, score) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def expected_f1(b: float, tpr: float, fpr: float) -> float:
    """F1 at base rate b for a detector with the given TPR and FPR."""
    return 2 * b * tpr / (b * tpr + b + (1 - b) * fpr)


# ---------------------------------------------------------------- loading

def load_preds() -> pd.DataFrame:
    """One row per (testset, id, condition): pred_<detector> and score_<detector>."""
    out = None
    for d in DETECTORS:
        p = pd.read_csv(PRED_DIR / f"{d}.csv", dtype={"id": str})
        p = p.rename(columns={"pred": f"pred_{d}", "score": f"score_{d}"})
        p = p[["testset", "id", "condition", f"pred_{d}", f"score_{d}"]]
        out = p if out is None else out.merge(p, on=["testset", "id", "condition"], how="outer")
    if out.isna().any().any():
        sys.exit("A prediction file is missing rows that another one has")
    return out


def scored_sets(preds: pd.DataFrame) -> dict:
    """Test set name -> gold labels joined with plain predictions."""
    plain = preds[preds["condition"] == "plain"].drop(columns="condition")
    sets = {}
    for name, gold in load_gold(TESTSET, HH_PATH).items():
        if name not in [HH] + REDDIT:
            continue
        df = gold.merge(plain[plain["testset"] == (HH if name == HH else gold["community"][0])],
                        on="id", how="left", validate="one_to_one")
        if df[[f"pred_{d}" for d in DETECTORS]].isna().any().any():
            sys.exit(f"{name}: some labelled items have no prediction")
        sets[name] = df
    sets[POOLED] = pd.concat([sets[c] for c in GAMING], ignore_index=True)
    return sets


def gaming_items(preds: pd.DataFrame) -> pd.DataFrame:
    """Gaming gold labels with plain and gloss predictions side by side, and the gloss."""
    gold = pd.read_csv(TESTSET, dtype={"id": str}).rename(columns={"funny": "y"})
    gold = gold[gold["community"].isin(GAMING)]
    gloss = pd.read_csv(GLOSS_PATH, dtype={"id": str}, keep_default_na=False)[["id", "gloss"]]
    wide = preds[preds["testset"].isin(GAMING)].pivot(index="id", columns="condition")
    wide.columns = [f"{col}_{cond}" for col, cond in wide.columns]
    items = gold.merge(gloss, on="id").merge(wide, left_on="id", right_index=True)
    items["has_gloss"] = items["gloss"] != ""
    return items.reset_index(drop=True)


def shared_labels() -> pd.DataFrame:
    """funny label of every annotator on the items all three labelled (wide)."""
    frames = []
    for path in sorted(LABEL_DIR.glob("sheet_*.csv")):
        s = pd.read_csv(path, dtype={"id": str})
        frames.append(s[["id", "funny"]].assign(annotator=path.stem[len("sheet_"):]))
    wide = pd.concat(frames).pivot(index="id", columns="annotator", values="funny")
    return wide.dropna().astype(int)


# ---------------------------------------------------------------- C5 tables

def gap_mcc_table(sets: dict) -> pd.DataFrame:
    rows = []
    for d in DETECTORS:
        hh = rates(sets[HH]["y"].values == 1, sets[HH][f"pred_{d}"].values == 1)
        for name in [HH] + REDDIT + [POOLED]:
            df = sets[name]
            y, p = df["y"].values == 1, df[f"pred_{d}"].values == 1
            point = rates(y, p)
            idx = resample(community_strata(df), rng_for("mcc", d, name))
            draws = rates(y[idx], p[idx])
            b = y.mean()
            rows.append({
                "detector": d, "testset": name, "n": len(df), "base_rate": b,
                "pred_funny": p.mean(), "f1": point["f1"], "all_joke_f1": all_joke_f1(y),
                "f1_at_hh_rates": float("nan") if name == HH else expected_f1(b, hh["tpr"], hh["fpr"]),
                "mcc": point["mcc"], "mcc_ci_low": ci(draws["mcc"])[0], "mcc_ci_high": ci(draws["mcc"])[1],
                "bal_acc": point["bal_acc"],
                "auc": auc(y, df[f"score_{d}"].values) if d in SCORED else float("nan"),
            })
    return pd.DataFrame(rows)


def gap_diffs_table(sets: dict) -> pd.DataFrame:
    rows = []
    game = sets[POOLED]
    for d in DETECTORS:
        for ctrl in ["jokes", "funny"]:
            other = sets[ctrl]
            rng = rng_for("diff", d, ctrl)
            ig, io = resample(community_strata(game), rng), resample(community_strata(other), rng)
            g = rates(game["y"].values[ig] == 1, game[f"pred_{d}"].values[ig] == 1)
            o = rates(other["y"].values[io] == 1, other[f"pred_{d}"].values[io] == 1)
            pg = rates(game["y"].values == 1, game[f"pred_{d}"].values == 1)
            po = rates(other["y"].values == 1, other[f"pred_{d}"].values == 1)
            rows.append({
                "comparison": f"gaming_pooled - {ctrl}", "detector": d,
                "f1_diff": pg["f1"] - po["f1"], "f1_ci_low": ci(g["f1"] - o["f1"])[0],
                "f1_ci_high": ci(g["f1"] - o["f1"])[1],
                "all_joke_f1_diff": all_joke_f1(game["y"]) - all_joke_f1(other["y"]),
                "mcc_diff": pg["mcc"] - po["mcc"], "mcc_ci_low": ci(g["mcc"] - o["mcc"])[0],
                "mcc_ci_high": ci(g["mcc"] - o["mcc"])[1],
            })
    # Gap from HaHackathon, detector a minus detector b (same items for both detectors)
    hh = sets[HH]
    for a, b in [("llm", "thinc"), ("llm", "roberta"), ("thinc", "roberta")]:
        rng = rng_for("gapdiff", a, b)
        ig, ih = resample(community_strata(game), rng), resample(community_strata(hh), rng)

        def gap(det, gi, hi):
            g = rates(game["y"].values[gi] == 1, game[f"pred_{det}"].values[gi] == 1)["f1"]
            h = rates(hh["y"].values[hi] == 1, hh[f"pred_{det}"].values[hi] == 1)["f1"]
            return g - h

        point = gap(a, slice(None), slice(None)) - gap(b, slice(None), slice(None))
        draws = gap(a, ig, ih) - gap(b, ig, ih)
        rows.append({"comparison": f"gaming gap: {a} - {b}", "detector": f"{a} vs {b}",
                     "f1_diff": point, "f1_ci_low": ci(draws)[0], "f1_ci_high": ci(draws)[1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C4 tables

def half_subset(items: pd.DataFrame, half) -> pd.DataFrame:
    return items if half is None else items[items["half"] == half].reset_index(drop=True)


def ingroup_tables(items: pd.DataFrame):
    cells, diffs = [], []
    for d in DETECTORS:
        for label, half in HALVES.items():
            sub = half_subset(items, half)
            groups = {g: sub[sub["ingroup"] == g].reset_index(drop=True) for g in (1, 0)}
            draws = {}
            for g, df in groups.items():
                y, p = df["y"].values == 1, df[f"pred_{d}_plain"].values == 1
                point = rates(y, p)
                cells.append({
                    "detector": d, "half": label, "ingroup": g, "n": len(df),
                    "humorous": int(y.sum()), "f1": point["f1"], "all_joke_f1": all_joke_f1(y),
                    "mcc": point["mcc"], "tpr": point["tpr"], "fpr": point["fpr"],
                    "auc": auc(y, df[f"score_{d}_plain"].values) if d in SCORED else float("nan"),
                })
                idx = resample(community_strata(df), rng_for("ingroup", d, label, g))
                draws[g] = rates(y[idx], p[idx])
            row = {"detector": d, "half": label}
            for stat in ["f1", "mcc", "tpr", "fpr"]:
                point = cells[-2][stat] - cells[-1][stat]
                lo, hi = ci(draws[1][stat] - draws[0][stat])
                row.update({f"{stat}_diff": point, f"{stat}_ci_low": lo, f"{stat}_ci_high": hi})
            diffs.append(row)
    return pd.DataFrame(cells), pd.DataFrame(diffs)


def gloss_did_table(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d in DETECTORS:
        for label, keep in [("all gaming comments", None), ("glossed comments only", True)]:
            sub = items if keep is None else items[items["has_gloss"]].reset_index(drop=True)
            gains, draws = {}, {}
            for g in (1, 0):
                df = sub[sub["ingroup"] == g].reset_index(drop=True)
                y = df["y"].values == 1
                plain, gloss = df[f"pred_{d}_plain"].values == 1, df[f"pred_{d}_gloss"].values == 1
                gains[g] = rates(y, gloss)["f1"] - rates(y, plain)["f1"]
                idx = resample(community_strata(df), rng_for("did", d, label, g))
                draws[g] = rates(y[idx], gloss[idx])["f1"] - rates(y[idx], plain[idx])["f1"]
            lo, hi = ci(draws[1] - draws[0])
            rows.append({"detector": d, "items": label,
                         "n_ingroup": int((sub["ingroup"] == 1).sum()),
                         "n_not_ingroup": int((sub["ingroup"] == 0).sum()),
                         "gain_ingroup": gains[1], "gain_not_ingroup": gains[0],
                         "did": gains[1] - gains[0], "did_ci_low": lo, "did_ci_high": hi})
    return pd.DataFrame(rows)


def gloss_flips_table(items: pd.DataFrame) -> pd.DataFrame:
    """Gloss changes vs changing the same number of predictions at random."""
    rows = []
    glossed = items[items["has_gloss"]]
    for d in DETECTORS:
        for g in (1, 0):
            df = glossed[glossed["ingroup"] == g]
            y = df["y"].values == 1
            plain, gloss = df[f"pred_{d}_plain"].values == 1, df[f"pred_{d}_gloss"].values == 1
            up, down = ~plain & gloss, plain & ~gloss
            gain = rates(y, gloss)["f1"] - rates(y, plain)["f1"]

            # Random changes: flip up.sum() of the plain-"not funny" items and
            # down.sum() of the plain-"funny" items, chosen at random
            rng = rng_for("flips", d, g)
            y0, y1 = y[~plain], y[plain]
            pick0 = np.argsort(rng.random((N_BOOT, len(y0))), axis=1)[:, :up.sum()]
            pick1 = np.argsort(rng.random((N_BOOT, len(y1))), axis=1)[:, :down.sum()]
            up_hits, down_hits = y0[pick0].sum(axis=1), y1[pick1].sum(axis=1)
            tp0, fp0, fn0 = np.sum(y & plain), np.sum(~y & plain), np.sum(y & ~plain)
            tp = tp0 + up_hits - down_hits
            fp = fp0 + (up.sum() - up_hits) - (down.sum() - down_hits)
            fn = fn0 - up_hits + down_hits
            chance = 2 * tp / (2 * tp + fp + fn) - rates(y, plain)["f1"]

            rows.append({
                "detector": d, "subset": "ingroup" if g else "not ingroup", "n": len(df),
                "to_funny": int(up.sum()), "to_funny_correct": int(np.sum(up & y)),
                "humour_rate_among_plain_not_funny": y0.mean(),
                "to_not": int(down.sum()), "to_not_correct": int(np.sum(down & ~y)),
                "f1_gain": gain, "random_gain_mean": chance.mean(),
                "excess_over_random": gain - chance.mean(), "p_random_at_least": np.mean(chance >= gain),
            })
    return pd.DataFrame(rows)


def gloss_effects_table(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d in DETECTORS:
        for g in (1, 0):
            for has in (True, False):
                df = items[(items["ingroup"] == g) & (items["has_gloss"] == has)]
                y = df["y"].values == 1
                p, q = df[f"pred_{d}_plain"].values == 1, df[f"pred_{d}_gloss"].values == 1
                rows.append({
                    "detector": d, "subset": "ingroup" if g else "not ingroup",
                    "gloss": "non-empty" if has else "empty (same text)", "n": len(df),
                    "humorous": int(y.sum()),
                    "pred_funny_plain": p.mean(), "pred_funny_gloss": q.mean(),
                    "precision_plain": y[p].mean(), "precision_gloss": y[q].mean(),
                    "recall_plain": p[y].mean(), "recall_gloss": q[y].mean(),
                    "changed": int(np.sum(p != q)),
                    "changed_to_funny": int(np.sum(~p & q)), "changed_to_not": int(np.sum(p & ~q)),
                })
    return pd.DataFrame(rows)


def shared_items(items: pd.DataFrame, sets: dict) -> tuple:
    """Shared items (labelled by all three) with gold, annotator labels and plain preds."""
    wide = shared_labels()
    reddit = pd.concat([sets[c] for c in REDDIT], ignore_index=True).set_index("id")
    shared = reddit.loc[wide.index].join(wide).reset_index()
    return shared, list(wide.columns)


def human_f1_table(shared: pd.DataFrame, people: list) -> pd.DataFrame:
    rows = []
    for comm in REDDIT + [POOLED]:
        g = shared[shared["community"].isin(GAMING if comm == POOLED else [comm])]
        pair_f1 = [f1(g[a].values, g[b].values) for a, b in combinations(people, 2)]
        row = {"community": comm, "n": len(g), "humorous": int(g["y"].sum()),
               "human_pair_f1_mean": float(np.mean(pair_f1)),
               "human_pair_f1_min": min(pair_f1), "human_pair_f1_max": max(pair_f1)}
        for d in DETECTORS:
            row[f"{d}_f1"] = f1(g["y"].values, g[f"pred_{d}"].values)
        rows.append(row)
    return pd.DataFrame(rows)


def human_compare_table(shared: pd.DataFrame, people: list) -> pd.DataFrame:
    g = shared[shared["community"].isin(GAMING)].reset_index(drop=True)
    labels = {a: g[a].values == 1 for a in people}
    pairs = list(combinations(people, 2))
    unanimous = g[people].nunique(axis=1).values == 1

    def pair_mean(idx):
        return np.mean([rates(labels[a][idx], labels[b][idx])["f1"] for a, b in pairs], axis=0)

    rows = []
    for d in DETECTORS:
        p = g[f"pred_{d}"].values == 1
        idx = resample(community_strata(g), rng_for("human", d))

        def vs_each(ix):
            return np.mean([rates(labels[a][ix], p[ix])["f1"] for a in people], axis=0)

        everything = np.arange(len(g))
        lead_draws = vs_each(idx) - pair_mean(idx)
        wrong = p != (g["y"].values == 1)
        rows.append({
            "detector": d, "n": len(g), "f1_vs_majority": f1(g["y"].values, p),
            "f1_vs_each_annotator": vs_each(everything), "human_pair_f1": pair_mean(everything),
            "lead_over_pairs": vs_each(everything) - pair_mean(everything),
            "lead_ci_low": ci(lead_draws)[0], "lead_ci_high": ci(lead_draws)[1],
            "n_unanimous": int(unanimous.sum()), "error_rate_unanimous": wrong[unanimous].mean(),
            "n_split": int((~unanimous).sum()), "error_rate_split": wrong[~unanimous].mean(),
        })
    return pd.DataFrame(rows)


def error_pool(items: pd.DataFrame) -> pd.DataFrame:
    cols = [f"pred_{d}_plain" for d in DETECTORS]
    wrong = items[items[cols].ne(items["y"], axis=0).all(axis=1)].copy()
    wrong["error"] = wrong["y"].map({1: "false negative", 0: "false positive"})
    keep = ["community", "error", "ingroup", "half", "n_labels", "id", "text", "gloss"]
    return wrong[keep].sort_values(["community", "error", "ingroup", "id"])


# ---------------------------------------------------------------- main

NOTE_BOOT = "10,000 bootstrap resamples, 95% percentile CIs, items resampled within each community."


def main():
    preds = load_preds()
    sets = scored_sets(preds)
    items = gaming_items(preds)
    shared, people = shared_items(items, sets)

    in_cells, in_diffs = ingroup_tables(items)
    tables = [
        (gap_mcc_table(sets), "gap_mcc", "Gap table with base-rate-robust metrics",
         "mcc: Matthews correlation (0 = chance). bal_acc: mean of TPR and 1 - FPR. auc: from "
         "the probability score (the zero-shot LLM gives none). f1_at_hh_rates: the F1 this "
         "detector would get at this base rate if it kept its HaHackathon TPR and FPR, so "
         "f1_at_hh_rates minus f1 is the part of the gap that base rate does not explain. "
         + NOTE_BOOT),
        (gap_diffs_table(sets), "gap_diffs", "Gaming vs the controls, and gaps compared between detectors",
         "First rows: pooled gaming minus a control set (independent resamples). all_joke_f1_diff "
         "is the change in F1 of calling everything a joke, i.e. the part a base-rate change alone "
         "produces. Last rows: pooled gaming gap from HaHackathon (gaming F1 minus HaHackathon F1) "
         "for one detector minus another, with the same items resampled for both. " + NOTE_BOOT),
        (in_cells, "ingroup_rates", "In-group vs non-in-group gaming comments, by half",
         "Plain text. half: all gaming comments, or only the random or pre-screened half. "
         "all_joke_f1: F1 of calling every comment a joke."),
        (in_diffs, "ingroup_diffs", "In-group minus non-in-group, by half",
         "Plain text. Positive fpr_diff: more false alarms on in-group comments. The two groups "
         "are resampled independently. " + NOTE_BOOT),
        (gloss_did_table(items), "gloss_did", "Gloss gain on in-group comments minus gain on non-in-group comments",
         "gain: F1 with the gloss minus F1 without, on the same comments. did: gain_ingroup minus "
         "gain_not_ingroup; a positive did is what the missing-knowledge hypothesis predicts. "
         "'glossed comments only' drops comments with an empty gloss (identical text in both "
         "conditions). Paired within a group, independent between groups. " + NOTE_BOOT),
        (gloss_flips_table(items), "gloss_flips", "Predictions the gloss changed, against random changes",
         "Glossed comments only. to_funny_correct: changes to 'funny' on humorous comments; "
         "to_not_correct: changes to 'not funny' on non-humorous comments. random_gain_mean: mean F1 "
         "change when the same numbers of predictions are changed at random within the subset "
         "(10,000 draws); excess_over_random is the actual gain minus that, and p_random_at_least "
         "the share of random draws that do at least as well."),
        (gloss_effects_table(items), "gloss_effects", "What the gloss does to the predictions (900 gaming comments)",
         "pred_funny: share of comments predicted funny. Comments with an empty gloss were sent "
         "with identical text in both conditions, so changes there are run-to-run noise (only "
         "the zero-shot LLM is not deterministic)."),
        (human_f1_table(shared, people), "human_f1", "Human agreement as F1, next to the detectors (250 shared items)",
         "human_pair_f1: F1 on the humorous class between two annotators, for each of the three "
         "pairs (symmetric, so no annotator is treated as gold). Detector columns: F1 against the "
         "majority label on the same items. 50 items per community; read the pooled row first."),
        (human_compare_table(shared, people), "human_compare",
         "Detectors vs annotators on the 150 shared gaming comments",
         "f1_vs_each_annotator: mean F1 of the detector against each annotator in turn, measured "
         "the same way as human_pair_f1 (mean over the three annotator pairs). lead_over_pairs: "
         "the difference. Error rates are against the majority label, on comments all three "
         "annotators labelled the same (unanimous) or not (split). " + NOTE_BOOT),
    ]
    for df, stem, title, note in tables:
        write_table(df, OUT_DIR / stem, title, note)
        print(f"  {stem}: {len(df)} rows -> {OUT_DIR / stem}.csv / .md")

    pool = error_pool(items)
    pool.to_csv(OUT_DIR / "error_pool.csv", index=False)
    print(f"  error_pool: {len(pool)} gaming comments wrong for all three detectors -> "
          f"{OUT_DIR / 'error_pool.csv'}")


if __name__ == "__main__":
    main()
