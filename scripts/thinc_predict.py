"""B3 & B4: Run trained THInC (normalized) on Reddit sample (plain) and glosses.

Reuses:
  - models/thinc_normalized.pkl.gz (from B2)
  - data/interim/thinc_b2_normalized_hahackathon_test.csv (1,000 HaHackathon rows)

Writes (matching TASKS.md §3):
  - predictions/thinc.csv           (3,396 rows: 1,000 haha + 1,496 plain + 900 gloss)
  - predictions/thinc_theories.csv  (same 3,396 rows, per-theory probabilities)

Usage:
  python scripts/thinc_predict.py --device cuda
  python scripts/thinc_predict.py --device cuda --skip-gloss   # B3 only
"""

import argparse
import gzip
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import thinc_series as S
from thinc_train import THEORIES, features_from_series, predict_bundle

CLEAN_DIR = Path("data/clean")
SAMPLE_CSV = Path("data/samples/sample.csv")
GLOSS_CSV = Path("data/gloss/glosses.csv")
HAHA_PRED_CSV = Path("data/interim/thinc_b2_normalized_hahackathon_test.csv")
MODEL_PATH = Path("models/thinc_normalized.pkl.gz")
SERIES_CACHE = Path("data/interim/thinc_series_reddit.pkl")
PRED_DIR = Path("predictions")

warnings.filterwarnings("ignore")


def load_sample_texts() -> pd.DataFrame:
    """Join sample.csv with data/clean/<community>.csv to get normalized text."""
    sample = pd.read_csv(SAMPLE_CSV, dtype={"id": str, "community": str})
    if "text" in sample.columns:
        sample["text"] = sample["text"].fillna("")
        return sample[["id", "community", "text"]]

    text_map = {}
    for comm in sample["community"].unique():
        clean_path = CLEAN_DIR / f"{comm}.csv"
        if not clean_path.exists():
            raise FileNotFoundError(
                f"Expected cleaned text file {clean_path} for community '{comm}'"
            )
        cdf = pd.read_csv(clean_path, dtype={"id": str})
        for row in cdf.itertuples():
            text_map[(comm, str(row.id))] = row.text if isinstance(row.text, str) else ""

    sample["text"] = [
        text_map[(c, i)] for c, i in zip(sample["community"], sample["id"])
    ]
    return sample[["id", "community", "text"]]


def predict_rows(bundle, df: pd.DataFrame, cache: dict, key_fn, condition: str):
    """Build features from cached series and return (main_df, theories_df)."""
    rows = [cache.get(key_fn(r)) for r in df.itertuples()]
    X, _bad = features_from_series(rows, f"{condition} ({len(df)} rows)")
    p_ens, p_theories = predict_bundle(bundle, X)
    thresh = bundle["threshold"]

    base = pd.DataFrame({
        "testset": df["community"].tolist(),
        "id": df["id"].tolist(),
        "condition": condition,
    })
    main_df = base.assign(
        score=np.round(p_ens, 6),
        pred=(p_ens > thresh).astype(int),
    )
    theories_df = base.assign(
        **{t: np.round(p_theories[t], 6) for t in THEORIES}
    )
    return main_df, theories_df


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default=None, help="cuda, mps, or cpu (default: auto)")
    parser.add_argument("--skip-gloss", action="store_true", help="run B3 (plain) only")
    args = parser.parse_args()

    # 1. Load sample (B3) and optionally glosses (B4)
    sample_df = load_sample_texts()
    plain_text = {
        (r.community, r.id): r.text for r in sample_df.itertuples()
    }

    items = {f"plain:{r.community}:{r.id}": r.text for r in sample_df.itertuples()}

    gloss_df = None
    gloss_key_map = {}  # (community, id) -> cache key (reuses plain if unchanged)
    if not args.skip_gloss:
        gloss_df = pd.read_csv(GLOSS_CSV, dtype={"id": str, "community": str})
        gloss_df["text_gloss"] = gloss_df["text_gloss"].fillna("")
        reused = 0
        for r in gloss_df.itertuples():
            pkey = f"plain:{r.community}:{r.id}"
            gkey = f"gloss:{r.community}:{r.id}"
            if r.text_gloss == plain_text.get((r.community, r.id), None):
                gloss_key_map[(r.community, r.id)] = pkey
                reused += 1
            else:
                gloss_key_map[(r.community, r.id)] = gkey
                items[gkey] = r.text_gloss
        print(f"B4 glosses: {len(gloss_df)} total, {reused} identical to plain (reusing series), "
              f"{len(gloss_df) - reused} unique to compute")

    # 2. Compute & cache the 13 time series (resumable)
    cache, failures = S.compute_series(items, SERIES_CACHE, device=args.device)
    if failures:
        print(f"Warning: {len(failures)} texts had series failures (will use NaN fallback):")
        for k, v in list(failures.items())[:5]:
            print("  ", k, v)

    # 3. Load trained B2 model bundle
    print(f"Loading model bundle: {MODEL_PATH}")
    with gzip.open(MODEL_PATH, "rb") as fh:
        bundle = pickle.load(fh)

    # 4. Assemble predictions: HaHackathon + Reddit plain + Reddit gloss
    haha = pd.read_csv(HAHA_PRED_CSV, dtype={"id": str})
    haha_main = haha[["testset", "id", "condition", "score", "pred"]].copy()
    haha_main["score"] = haha_main["score"].round(6)
    haha_theories = haha[["testset", "id", "condition", *THEORIES]].copy()
    for t in THEORIES:
        haha_theories[t] = haha_theories[t].round(6)

    plain_main, plain_theories = predict_rows(
        bundle, sample_df, cache,
        key_fn=lambda r: f"plain:{r.community}:{r.id}",
        condition="plain",
    )

    main_parts = [haha_main, plain_main]
    theory_parts = [haha_theories, plain_theories]

    if gloss_df is not None:
        gloss_main, gloss_theories = predict_rows(
            bundle, gloss_df, cache,
            key_fn=lambda r: gloss_key_map[(r.community, r.id)],
            condition="gloss",
        )
        main_parts.append(gloss_main)
        theory_parts.append(gloss_theories)

    out_main = pd.concat(main_parts, ignore_index=True)
    out_theories = pd.concat(theory_parts, ignore_index=True)

    # Sanity checks
    assert not out_main["score"].isna().any(), "NaN found in ensemble scores!"
    assert not out_theories[THEORIES].isna().any().any(), "NaN found in theory scores!"

    PRED_DIR.mkdir(exist_ok=True)
    main_path = PRED_DIR / "thinc.csv"
    theories_path = PRED_DIR / "thinc_theories.csv"
    out_main.to_csv(main_path, index=False)
    out_theories.to_csv(theories_path, index=False)

    print(f"\nWrote {main_path} ({len(out_main)} rows)")
    print(f"Wrote {theories_path} ({len(out_theories)} rows)")
    print(out_main.groupby(["condition", "testset"]).size().to_string())


if __name__ == "__main__":
    main()