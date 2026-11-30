"""B2: retrain THInC on normalized HaHackathon text and evaluate it.

Two steps (each resumable):

  1. series  - compute the 13 time series for the 10,000 normalized HaHackathon
               texts (train/dev/test). Slow on CPU (hours); cached, checkpointed.
  2. train   - build proxy features, train the four theory EBMs, fit the
               ensemble weights on dev, refit on train+dev, evaluate on test.

Variants of `train` (all Llama-free except `paper`):
  normalized  the B2 deliverable: lowercase/no-punctuation text from
              data/clean/hahackathon_*.csv, features computed here.
  original    the format-cost reference: the authors' own saved series for the
              ORIGINAL-format text (Llama dropped), same features, same training.
  paper       sanity check: the authors' saved proxy_features.pickle (Llama
              included) with this training code. Should land near the notebook's
              ensemble F1 of 0.8508.

Usage:
  python scripts/thinc_train.py series --limit 30        # time a small batch first
  python scripts/thinc_train.py series                   # the full run (resumable)
  python scripts/thinc_train.py train --variant normalized
  python scripts/thinc_train.py train --variant original --saves <thinc saves dir>
  python scripts/thinc_train.py train --variant paper    --saves <thinc saves dir>

Decisions (TASKS.md): Llama skipped; decision threshold 0.5 (D5).
"""

import argparse
import gzip
import json
import pickle
import platform
import time
import warnings
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score)

import thinc_features as T
import thinc_series as S

HAHA_DIR = Path("data/clean")
INTERIM = Path("data/interim")
RESULTS = Path("results")
MODELS = Path("models")
SERIES_CACHE = INTERIM / "thinc_series_hahackathon.pkl"
SPLITS = ("train", "dev", "test")
THEORIES = list(T.THEORY_INDEX)  # incongruity, surprise, superiority, relief
# authors' saved lists are [train jokes, dev jokes, test jokes, train non-jokes, ...]
ORIGINAL_SPLIT_IDX = {"train": (0, 3), "dev": (1, 4), "test": (2, 5)}
PAPER_ENSEMBLE_F1 = 0.8508  # notebook cell 142 output, for reference only

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# step 1: series
# ---------------------------------------------------------------------------


def read_haha(split):
    return pd.read_csv(HAHA_DIR / f"hahackathon_{split}.csv", dtype={"id": str})


def cmd_series(args):
    items = {}
    for split in SPLITS:
        for row in read_haha(split).itertuples():
            items[f"{split}:{row.id}"] = row.text if isinstance(row.text, str) else ""
    n = args.limit or len(items)
    t0 = time.time()
    cache, failures = S.compute_series(items, SERIES_CACHE, device=args.device,
                                       limit=args.limit)
    secs = time.time() - t0
    done = sum(1 for k in items if all(s in cache.get(k, {}) for s in T.SERIES_NO_LLAMA))
    print(f"\n{done}/{len(items)} texts have all 13 series -> {SERIES_CACHE}")
    if failures:
        print(f"{len(failures)} texts had failures, e.g.:")
        for k, v in list(failures.items())[:5]:
            print("  ", k, v)
    if args.limit:
        print(f"\nTimed {n} texts in {secs/60:.1f} min (includes model loading), so the "
              f"full {len(items)} would take at most ~{secs / n * len(items) / 3600:.1f} h.")


# ---------------------------------------------------------------------------
# step 2: data for each variant
# ---------------------------------------------------------------------------


def features_from_series(rows, label):
    """rows: list of {series: values} (or None). A row that cannot be featurised
    becomes an all-NaN row (EBMs accept missing values) and is counted."""
    cols = T.expected_columns(include_llama=False)
    feats, bad = [], 0
    with np.errstate(all="ignore"):
        for ts in rows:
            try:
                if ts is None or any(n not in ts for n in T.SERIES_NO_LLAMA):
                    raise KeyError("missing series")
                feats.append(T.build_features(
                    {n: ts[n] for n in T.SERIES_NO_LLAMA},
                    include_llama=False, posneg_source="sentiment"))
            except Exception:
                bad += 1
                feats.append({c: np.nan for c in cols})
    print(f"  {label}: {len(rows)} rows, {bad} unfeaturisable (all-NaN)")
    return pd.DataFrame(feats, columns=cols), bad


def load_normalized(args):
    cache = S.load_cache(SERIES_CACHE)
    data, ids, total_bad = {}, {}, 0
    for split in SPLITS:
        df = read_haha(split)
        X, bad = features_from_series([cache.get(f"{split}:{i}") for i in df["id"]],
                                      f"normalized {split}")
        total_bad += bad
        data[split] = (X, df["is_humor"].astype(int).to_numpy())
        ids[split] = df["id"].tolist()
    if total_bad > 0.01 * 10_000:
        raise SystemExit(f"{total_bad} rows lack series. Run `series` to completion first.")
    return data, ids, T.theory_columns(False), [
        "Text is the lowercased, punctuation-stripped `text` column of data/clean/hahackathon_*.csv.",
    ]


def load_original(args):
    saves = Path(args.saves)
    ser = {n: pickle.load(open(saves / f"{n}.pickle", "rb")) for n in T.SERIES_NO_LLAMA}
    data = {}
    for split, (a, b) in ORIGINAL_SPLIT_IDX.items():
        nj, nn = len(ser["negativity"][a]), len(ser["negativity"][b])
        rows = ([{n: ser[n][a][r] for n in ser} for r in range(nj)]
                + [{n: ser[n][b][r] for n in ser} for r in range(nn)])
        X, _ = features_from_series(rows, f"original {split}")
        data[split] = (X, np.array([1] * nj + [0] * nn))
    return data, None, T.theory_columns(False), [
        "Features come from the authors' saved ORIGINAL-format series with the Llama "
        "series dropped, recomputed with this repo's feature code (not the saved "
        "proxy_features.pickle).",
    ]


def load_paper(args):
    out = pd.read_pickle(Path(args.saves) / "proxy_features.pickle")
    df_train, df_dev, df_test, y_train, y_dev, y_test = out[:6]
    data = {"train": (df_train, np.asarray(y_train)), "dev": (df_dev, np.asarray(y_dev)),
            "test": (df_test, np.asarray(y_test))}
    cols = {t: [df_train.columns[i] for i in idx] for t, idx in T.THEORY_INDEX.items()}
    return data, None, cols, [
        "Authors' saved proxy_features.pickle (original format, Llama INCLUDED). "
        "This is a code check, not a result for this project.",
    ]


LOADERS = {"normalized": load_normalized, "original": load_original, "paper": load_paper}


# ---------------------------------------------------------------------------
# training and evaluation (notebook cells 135-142)
# ---------------------------------------------------------------------------


def fit_ebms(X, y, theory_cols, interactions, n_jobs):
    from interpret.glassbox import ExplainableBoostingClassifier

    ebms = {}
    for theory in THEORIES:
        cols = theory_cols[theory]
        k = comb(len(cols), 2) if interactions is None else interactions
        print(f"  fitting {theory}: {len(cols)} features, {k} interactions", flush=True)
        t0 = time.time()
        kwargs = {"n_jobs": n_jobs} if n_jobs else {}
        ebm = ExplainableBoostingClassifier(interactions=k, max_bins=100, **kwargs)
        ebm.fit(X[cols], y)
        print(f"    done in {(time.time() - t0) / 60:.1f} min", flush=True)
        ebms[theory] = ebm
    return ebms


def theory_probs(ebms, theory_cols, X):
    return np.vstack([ebms[t].predict_proba(X[theory_cols[t]])[:, 1] for t in THEORIES])


def blend(P, weights):
    w = np.asarray(weights, dtype=float)
    return (P * w[:, None]).sum(axis=0) / w.sum()  # soft vote, same as mlxtend


def optimise_weights(P_dev, y_dev):
    """Nelder-Mead on 1 - average precision (dev), as in notebook cell 137."""
    def objective(w):
        return 1.0 if np.sum(w) <= 0 else 1 - average_precision_score(y_dev, blend(P_dev, w))

    res = minimize(objective, [1.0] * 4, bounds=((0, 5),) * 4, method="nelder-mead")
    return [float(v) for v in res.x], float(1 - res.fun)


def metrics(y, p, threshold):
    pred = (p > threshold).astype(int)
    return {"f1": float(f1_score(y, pred)), "precision": float(precision_score(y, pred)),
            "recall": float(recall_score(y, pred)), "accuracy": float(accuracy_score(y, pred)),
            "average_precision": float(average_precision_score(y, p)),
            "positive_rate": float(pred.mean())}


def predict_bundle(bundle, X):
    """For B3/B4: (ensemble probability, {theory: probability}) for a feature frame."""
    P = theory_probs(bundle["ebms"], bundle["columns"], X)
    return blend(P, bundle["weights"]), dict(zip(THEORIES, P))


def cmd_train(args):
    t_start = time.time()
    print(f"variant: {args.variant}")
    data, ids, theory_cols, notes = LOADERS[args.variant](args)
    (X_tr, y_tr), (X_dv, y_dv), (X_te, y_te) = (data[s] for s in SPLITS)
    print("features per theory:", {t: len(c) for t, c in theory_cols.items()})

    print("stage 1: fit on train, find ensemble weights on dev")
    ebms = fit_ebms(X_tr, y_tr, theory_cols, args.interactions, args.n_jobs)
    weights, dev_ap = optimise_weights(theory_probs(ebms, theory_cols, X_dv), y_dv)
    print(f"  weights {np.round(weights, 3).tolist()}  (dev AP {dev_ap:.4f})")

    print("stage 2: refit on train+dev, evaluate on test")
    X_all, y_all = pd.concat([X_tr, X_dv]), np.concatenate([y_tr, y_dv])
    ebms = fit_ebms(X_all, y_all, theory_cols, args.interactions, args.n_jobs)
    P = theory_probs(ebms, theory_cols, X_te)
    p_ens = blend(P, weights)

    result = {
        "variant": args.variant, "threshold": args.threshold,
        "ensemble": metrics(y_te, p_ens, args.threshold),
        "theories": {t: metrics(y_te, P[i], args.threshold) for i, t in enumerate(THEORIES)},
        "weights": dict(zip(THEORIES, weights)), "dev_average_precision": dev_ap,
        "features_per_theory": {t: len(c) for t, c in theory_cols.items()},
        "n_test": int(len(y_te)),
        "paper_reference_ensemble_f1": PAPER_ENSEMBLE_F1,
        "deviations_from_paper_setup": T.DEVIATIONS + notes + [
            f"Decision threshold {args.threshold} (D5); the notebook uses argmax, which is the same at 0.5.",
            "Ensemble weights are fitted by Nelder-Mead on cached dev probabilities "
            "(same objective as the notebook; the notebook re-predicts every step).",
            "Soft voting is implemented directly instead of via mlxtend (same arithmetic).",
            "EBM settings match the notebook (all pairwise interactions, max_bins=100, "
            f"default seed); interactions override: {args.interactions}.",
        ],
        "versions": {"python": platform.python_version(),
                     "interpret": __import__("interpret").__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "seconds": round(time.time() - t_start),
    }
    RESULTS.mkdir(exist_ok=True)
    out_json = RESULTS / f"thinc_b2_{args.variant}.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n")

    if not args.no_save_models:
        # bagged_scores_ is ~80% of an EBM's size and only feeds uncertainty bars;
        # dropping it leaves predictions, importances and explain_* unchanged
        # (checked), and keeps a full model set to a few hundred MB, not ~1 GB.
        for ebm in ebms.values():
            if getattr(ebm, "bagged_scores_", None) is not None:
                ebm.bagged_scores_ = None
        MODELS.mkdir(exist_ok=True)
        bundle = {"ebms": ebms, "weights": weights, "columns": theory_cols,
                  "threshold": args.threshold, "variant": args.variant,
                  "include_llama": args.variant == "paper"}
        with gzip.open(MODELS / f"thinc_{args.variant}.pkl.gz", "wb") as fh:
            pickle.dump(bundle, fh, protocol=4)
    if ids is not None:  # B3 format, ready to concatenate
        INTERIM.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "testset": "hahackathon", "id": ids["test"], "condition": "plain",
            "score": p_ens, "pred": (p_ens > args.threshold).astype(int),
            **{t: P[i] for i, t in enumerate(THEORIES)},
        }).to_csv(INTERIM / f"thinc_b2_{args.variant}_hahackathon_test.csv", index=False)

    e = result["ensemble"]
    print(f"\n=== THInC B2 [{args.variant}] test set ({len(y_te)} items, threshold {args.threshold}) ===")
    print(f"  ensemble F1 {e['f1']:.4f}   precision {e['precision']:.4f}   recall {e['recall']:.4f}")
    for t in THEORIES:
        print(f"  {t:<12} F1 {result['theories'][t]['f1']:.4f}")
    if args.variant == "paper":
        print(f"  (notebook reports ensemble F1 {PAPER_ENSEMBLE_F1})")
    print(f"written: {out_json}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("series", help="compute + cache the normalized series")
    s.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    s.add_argument("--limit", type=int, default=None, help="only the first N texts (timing run)")
    t = sub.add_parser("train", help="build features, train, evaluate")
    t.add_argument("--variant", choices=list(LOADERS), required=True)
    t.add_argument("--saves", default="data/external/thinc_saves",
                   help="folder with THInC's saved *.pickle files (original/paper variants)")
    t.add_argument("--threshold", type=float, default=0.5, help="decision threshold (D5)")
    t.add_argument("--interactions", type=int, default=None,
                   help="override EBM interaction count (default: all pairs, like the notebook)")
    t.add_argument("--n-jobs", type=int, default=None)
    t.add_argument("--no-save-models", action="store_true")
    args = parser.parse_args()
    cmd_series(args) if args.cmd == "series" else cmd_train(args)


if __name__ == "__main__":
    main()
