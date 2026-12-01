"""B5: how do THInC's most important features shift from HaHackathon to gaming text?

For each theory (incongruity, surprise, superiority, relief) this takes the
features the trained EBM relies on most and compares each gaming set with the
HaHackathon test set in two ways:

  value shift         standardized mean difference (Cohen's d, pooled SD) of the
                      feature's value: gaming minus HaHackathon.
  contribution shift  difference in the feature's mean contribution to the
                      theory's log-odds (the EBM's own explanation), same sign.

Feature importance = the EBM's term importance, with each interaction term's
importance split equally between its two features. Contributions use the same
split, so a feature's contributions sum (with the other features') to the
theory's log-odds exactly.

Inputs (all from B2-B4; the plain condition only):
  models/thinc_normalized.pkl.gz
  data/interim/thinc_series_hahackathon.pkl, data/interim/thinc_series_reddit.pkl
  data/clean/hahackathon_test.csv, data/samples/sample.csv

Outputs (results/):
  thinc_feature_shift.csv         one row per theory x feature x gaming set
  thinc_theory_score_shift.csv    mean theory probability per set vs HaHackathon
  thinc_feature_shift.png         value-shift heatmaps (the B5 figure)
  thinc_contribution_shift.png    contribution-shift heatmaps
  thinc_feature_shift_summary.json

Usage:
  python scripts/thinc_feature_shift.py [--top-k 8]
"""

import argparse
import gzip
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import thinc_series as S
import thinc_train as TR

MODEL = Path("models/thinc_normalized.pkl.gz")
HAHA_CACHE = Path("data/interim/thinc_series_hahackathon.pkl")
REDDIT_CACHE = Path("data/interim/thinc_series_reddit.pkl")
HAHA_TEST = Path("data/clean/hahackathon_test.csv")
SAMPLE = Path("data/samples/sample.csv")
PREDS = Path("predictions/thinc.csv")
OUT = Path("results")
# testset name -> display label; the first three are the gaming communities
SETS = {"leagueoflegends": "r/leagueoflegends", "dota2": "r/dota2", "tf2": "r/tf2",
        "funny": "r/funny", "jokes": "r/jokes"}
HAHA = "hahackathon"

warnings.filterwarnings("ignore")


# data


def build_frames() -> dict:
    """{set name: feature DataFrame} for HaHackathon test and each community."""
    haha_cache, reddit_cache = S.load_cache(HAHA_CACHE), S.load_cache(REDDIT_CACHE)
    ids = pd.read_csv(HAHA_TEST, dtype={"id": str})["id"]
    frames, total_bad = {}, 0
    frames[HAHA], bad = TR.features_from_series(
        [haha_cache.get(f"test:{i}") for i in ids], "hahackathon test")
    total_bad += bad
    sample = pd.read_csv(SAMPLE, dtype={"id": str, "community": str})
    for comm in SETS:
        cids = sample.loc[sample["community"] == comm, "id"]
        frames[comm], bad = TR.features_from_series(
            [reddit_cache.get(f"plain:{comm}:{i}") for i in cids], comm)
        total_bad += bad
    if total_bad:
        raise SystemExit(f"{total_bad} rows lack series; finish B2-B4 first.")
    return frames


# EBM importance and contributions


def feature_importance(ebm) -> pd.Series:
    names = list(ebm.feature_names_in_)
    out = np.zeros(len(names))
    for feats, imp in zip(ebm.term_features_, np.asarray(ebm.term_importances(), float)):
        for f in feats:
            out[f] += imp / len(feats)
    return pd.Series(out, index=names).sort_values(ascending=False)


def feature_contributions(ebm, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row, per-feature contribution to the log-odds (interaction terms split)."""
    scores = np.asarray(ebm.eval_terms(X))
    names = list(ebm.feature_names_in_)
    C = np.zeros((len(X), len(names)))
    for j, feats in enumerate(ebm.term_features_):
        for f in feats:
            C[:, f] += scores[:, j] / len(feats)
    return pd.DataFrame(C, columns=names)


# statistics


def smd(a, b):
    """Cohen's d (a minus b, pooled SD) with a 95% CI. NaNs are dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return (np.nan,) * 3 + (n1, n2)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return (np.nan,) * 3 + (n1, n2)
    d = (a.mean() - b.mean()) / sp
    se = np.sqrt((n1 + n2) / (n1 * n2) + d * d / (2 * (n1 + n2)))
    return d, d - 1.96 * se, d + 1.96 * se, n1, n2


def mean_diff(a, b):
    """Difference in means (a minus b) with a Welch 95% CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return diff, diff - 1.96 * se, diff + 1.96 * se


# figure


def heatmaps(df, value, lo, hi, title, label, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmax = float(np.nanmax(np.abs(df[value]))) or 1.0
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.5), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))  # room for the footnote
    for ax, theory in zip(axes.ravel(), TR.THEORIES):
        sub = df[df["theory"] == theory]
        order = (sub.drop_duplicates("feature").sort_values("rank")["feature"].tolist())
        val = sub.pivot(index="feature", columns="set", values=value).loc[order, list(SETS)]
        sig = sub.assign(s=(sub[lo] > 0) | (sub[hi] < 0)).pivot(
            index="feature", columns="set", values="s").loc[order, list(SETS)]
        im = ax.imshow(val.to_numpy(float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(SETS)), [SETS[s] for s in SETS], fontsize=9)
        ax.set_yticks(range(len(order)), order, fontsize=8)
        ax.xaxis.tick_top()
        ax.set_title(f"{theory.capitalize()}: top {len(order)} features by EBM importance",
                     fontsize=11, pad=24)
        for i in range(val.shape[0]):
            for j in range(val.shape[1]):
                v = val.iat[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, f"{v:+.2f}" + ("*" if sig.iat[i, j] else ""), ha="center",
                        va="center", fontsize=8, color="white" if abs(v) > 0.6 * vmax else "black")
        ax.axvline(2.5, color="black", lw=1.2)  # gaming | control subreddits
    fig.colorbar(im, ax=axes, shrink=0.6, label=label)
    fig.suptitle(title, fontsize=13)
    fig.text(0.01, 0.005, "Rows: features. Columns: each set minus HaHackathon test. "
             "Left of the line: gaming communities; right: r/funny and r/jokes. "
             "* = 95% CI excludes 0 (not adjusted for multiple comparisons).", fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)




def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--top-k", type=int, default=8, help="features per theory")
    args = parser.parse_args()

    with gzip.open(MODEL, "rb") as fh:
        bundle = pickle.load(fh)
    frames = build_frames()
    OUT.mkdir(exist_ok=True)

    # sanity: reproduce the saved ensemble scores per set
    if PREDS.exists():
        saved = pd.read_csv(PREDS)
        saved = saved[saved["condition"] == "plain"].groupby("testset")["score"].mean()
        for name, X in frames.items():
            mine = TR.predict_bundle(bundle, X)[0].mean()
            ok = abs(mine - saved[name]) < 1e-3
            print(f"  mean ensemble score {name:<16} {mine:.4f} vs thinc.csv {saved[name]:.4f}"
                  f"  {'ok' if ok else 'MISMATCH'}")
            if not ok:
                raise SystemExit("cache/model do not reproduce predictions/thinc.csv")

    rows, score_rows, summary = [], [], {}
    for theory in TR.THEORIES:
        ebm, cols = bundle["ebms"][theory], bundle["columns"][theory]
        imp = feature_importance(ebm)
        top = imp.index[:args.top_k].tolist()
        contrib = {n: feature_contributions(ebm, X[cols]) for n, X in frames.items()}
        prob = {n: ebm.predict_proba(X[cols])[:, 1] for n, X in frames.items()}
        for rank, feat in enumerate(top, 1):
            for name in SETS:
                d, d_lo, d_hi, n1, n2 = smd(frames[name][feat], frames[HAHA][feat])
                c_diff, c_lo, c_hi = mean_diff(contrib[name][feat], contrib[HAHA][feat])
                rows.append({
                    "theory": theory, "feature": feat, "rank": rank,
                    "importance": float(imp[feat]), "set": name,
                    "n_set": n1, "n_haha": n2,
                    "mean_set": float(np.nanmean(frames[name][feat])),
                    "mean_haha": float(np.nanmean(frames[HAHA][feat])),
                    "smd": d, "smd_ci_low": d_lo, "smd_ci_high": d_hi,
                    "contrib_set": float(contrib[name][feat].mean()),
                    "contrib_haha": float(contrib[HAHA][feat].mean()),
                    "contrib_shift": c_diff, "contrib_ci_low": c_lo, "contrib_ci_high": c_hi,
                })
        for name in SETS:
            diff, lo, hi = mean_diff(prob[name], prob[HAHA])
            score_rows.append({"theory": theory, "set": name,
                               "mean_prob": float(prob[name].mean()),
                               "mean_prob_haha": float(prob[HAHA].mean()),
                               "diff": diff, "ci_low": lo, "ci_high": hi})
        summary[theory] = {"top_features": top,
                           "importance_share_of_top_k": float(imp[top].sum() / imp.sum())}

    df = pd.DataFrame(rows)
    scores = pd.DataFrame(score_rows)
    df.to_csv(OUT / "thinc_feature_shift.csv", index=False)
    scores.to_csv(OUT / "thinc_theory_score_shift.csv", index=False)
    heatmaps(df, "smd", "smd_ci_low", "smd_ci_high",
             "THInC feature value shift: gaming and control subreddits vs HaHackathon test",
             "standardized mean difference (Cohen's d)", OUT / "thinc_feature_shift.png")
    heatmaps(df, "contrib_shift", "contrib_ci_low", "contrib_ci_high",
             "THInC contribution shift (log-odds): gaming and control subreddits vs HaHackathon test",
             "difference in mean contribution to the theory's log-odds",
             OUT / "thinc_contribution_shift.png")

    # compact summary
    for theory in TR.THEORIES:
        sub = df[df["theory"] == theory]
        summary[theory]["mean_abs_smd_by_set"] = {
            s: float(sub[sub["set"] == s]["smd"].abs().mean()) for s in SETS}
        summary[theory]["share_of_top_features_with_ci_excluding_0"] = {
            s: float(((sub[sub["set"] == s]["smd_ci_low"] > 0)
                      | (sub[sub["set"] == s]["smd_ci_high"] < 0)).mean()) for s in SETS}
        summary[theory]["mean_theory_probability_diff_vs_haha"] = {
            s: float(scores[(scores["theory"] == theory) & (scores["set"] == s)]["diff"].iloc[0])
            for s in SETS}
    summary["top_k"] = args.top_k
    summary["note"] = ("plain condition; HaHackathon test n=1000; CIs not adjusted for "
                       "multiple comparisons; interaction-term importance and contribution "
                       "split equally between the two features")
    (OUT / "thinc_feature_shift_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\nmean |d| over each theory's top features (gaming sets | controls):")
    t = pd.DataFrame({th: summary[th]["mean_abs_smd_by_set"] for th in TR.THEORIES}).T
    print(t.rename(columns=SETS).round(2).to_string())
    print("\nmean theory probability minus HaHackathon:")
    print(scores.pivot(index="theory", columns="set", values="diff")[list(SETS)]
          .rename(columns=SETS).round(3).to_string())
    print(f"\nwritten to {OUT}/: thinc_feature_shift.csv/.png, thinc_contribution_shift.png, "
          "thinc_theory_score_shift.csv, thinc_feature_shift_summary.json")


if __name__ == "__main__":
    main()
