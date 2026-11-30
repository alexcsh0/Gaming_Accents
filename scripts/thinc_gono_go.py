"""THInC B1 go/no-go: run THInC's real feature step on 20 NEW gaming comments.

Replaces the first smoke test, which only ran 5 of the 13 non-Llama series and
never reached the numeric proxy features. This runs the whole pipeline from
the released notebook (scripts/thinc_features.py) with the Llama-2 group
skipped, as the proposal says:

  1. all 13 time series  (sentiment, emotion, offense, hate, stance,
     subjectivity, adult language, ConceptNet/GloVe ambiguity, spaCy
     morphosyntactic ambiguity)
  2. all numeric proxy features (notebook cell 102), 164 columns
  3. strict checks: no exceptions, right columns, no inf, and NaN only in the
     columns where the authors' own saved features also have NaN

PASS means "THInC stays in". Anything else is a documented failure.

Usage:
  python scripts/thinc_gono_go.py                 # full run
  python scripts/thinc_gono_go.py --device cpu    # if mps/cuda misbehaves
  python scripts/thinc_gono_go.py --fresh         # ignore cached series

Needs network the first time (Hugging Face models, GloVe via gensim, NLTK data,
ConceptNet dump). Series are cached in predictions/thinc_b1_series.json so a
rerun after fixing one group does not redo the others.
"""

# Use the OS certificate store when available. Fixes "CERTIFICATE_VERIFY_FAILED:
# unable to get issuer certificate" on some Windows setups (pip install truststore).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import argparse
import json
import platform
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import thinc_features as T

CLEAN_DIR = Path("data/clean")
SAMPLE_PATH = Path("data/samples/sample.csv")
PILOT_PATH = Path("data/samples/pilot.csv")
SERIES_CACHE = Path("predictions/thinc_b1_series.json")
FEATURES_OUT = Path("predictions/thinc_b1_features.csv")
REPORT_OUT = Path("predictions/thinc_b1_report.json")
CONCEPTNET = Path("data/raw/conceptnet-assertions-5.7.0.csv.gz")
GLOVE_LOCAL = Path("data/raw/glove-twitter-25.gz")
GLOVE_URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
             "glove-twitter-25/glove-twitter-25.gz")
EDGES_CACHE = Path("data/raw/b1_conceptnet_edges.json")
CONCEPTNET_URL = ("https://s3.amazonaws.com/conceptnet/downloads/2019/edges/"
                  "conceptnet-assertions-5.7.0.csv.gz")
COMMUNITIES = ("leagueoflegends", "dota2", "tf2")
N_PER_COMMUNITY = (7, 7, 6)
SEED = 419


def load_items() -> pd.DataFrame:
    """Same 20 items as the first smoke test: outside sample.csv and pilot.csv."""
    excluded = set()
    for path in (SAMPLE_PATH, PILOT_PATH):
        if path.exists():
            excluded.update(pd.read_csv(path, dtype={"id": str})["id"].astype(str))
    random.seed(SEED)
    parts = []
    for community, count in zip(COMMUNITIES, N_PER_COMMUNITY):
        df = pd.read_csv(CLEAN_DIR / f"{community}.csv", dtype={"id": str})
        df = df[(df["kind"] == "comment") & ~df["id"].isin(excluded)]
        parts.append(df.sample(n=count, random_state=SEED).assign(community=community))
    items = pd.concat(parts, ignore_index=True)
    if len(items) != 20:
        raise SystemExit(f"expected 20 items, got {len(items)}")
    return items


def load_cache(fresh: bool) -> dict:
    if SERIES_CACHE.exists() and not fresh:
        return json.loads(SERIES_CACHE.read_text())
    return {}


def save_cache(cache: dict) -> None:
    SERIES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    SERIES_CACHE.write_text(json.dumps(cache))


def have(cache, items, names) -> bool:
    return all(n in cache.get(i, {}) for i in items["id"] for n in names)


def record(failures, item_id, group, exc):
    failures.append({"id": item_id, "group": group,
                     "error": f"{exc.__class__.__name__}: {exc}"})
    print(f"  FAILED {group} on {item_id}: {exc.__class__.__name__}: {exc}")


def run_prefix_groups(items, cache, failures, builder):
    for key, (_, _, class_map) in T.PREFIX_MODELS.items():
        if have(cache, items, class_map):
            print(f"[{key}] cached")
            continue
        print(f"[{key}] running on {builder.device}")
        try:
            builder._load(key)  # load once; a download/load error is one failure
        except Exception as exc:
            record(failures, "ALL", key, exc)
            continue
        for _, row in items.iterrows():
            try:
                cache.setdefault(row["id"], {}).update(
                    builder.prefix_group(key, row["text"]))
            except Exception as exc:  # report every failure, then fail the run
                record(failures, row["id"], key, exc)
        builder.release(key)
        save_cache(cache)


def ensure_conceptnet():
    if CONCEPTNET.exists():
        return
    CONCEPTNET.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading ConceptNet dump to {CONCEPTNET} (large; one-off) ...")
    urllib.request.urlretrieve(CONCEPTNET_URL, CONCEPTNET)


def load_glove():
    """glove-twitter-25: local file first, then gensim's downloader."""
    if GLOVE_LOCAL.exists():
        from gensim.models import KeyedVectors

        print(f"[ambiguity] loading GloVe from {GLOVE_LOCAL}")
        return KeyedVectors.load_word2vec_format(str(GLOVE_LOCAL), binary=False)
    import gensim.downloader as api

    try:
        return api.load("glove-twitter-25")
    except Exception as exc:
        raise SystemExit(
            f"Could not download GloVe ({exc.__class__.__name__}: {exc}).\n"
            f"Fix: pip install truststore  (then rerun), or download\n  {GLOVE_URL}\n"
            f"in your browser and save it as {GLOVE_LOCAL}, then rerun.")


def run_ambiguity(items, cache, failures, builder):
    if have(cache, items, ["ambiguity"]):
        print("[ambiguity] cached")
        return
    import nltk

    for pkg in ("punkt", "punkt_tab", "wordnet", "stopwords", "omw-1.4"):
        nltk.download(pkg, quiet=True)  # returns False (no error) if it fails
    words = set()
    try:
        for text in items["text"]:
            words |= T.ambiguity_words(text)
    except LookupError as exc:
        raise SystemExit(
            f"NLTK data is missing ({exc.__class__.__name__}). The quiet download "
            "probably failed (SSL?). Try: pip install truststore, then rerun; or run "
            "python -m nltk.downloader punkt punkt_tab wordnet stopwords omw-1.4")

    edges = None
    if EDGES_CACHE.exists():
        cached = json.loads(EDGES_CACHE.read_text())
        if words <= set(cached["words"]):
            edges = cached["edges"]
            print("[ambiguity] ConceptNet edges cached")
    if edges is None:
        ensure_conceptnet()
        print(f"[ambiguity] streaming ConceptNet for {len(words)} words ...")
        edges = T.load_conceptnet_subset(CONCEPTNET, words)
        EDGES_CACHE.write_text(json.dumps({"words": sorted(words), "edges": edges}))
    glove = load_glove()
    lookup = T.make_ambiguity_lookup(edges, glove)
    for _, row in items.iterrows():
        try:
            cache.setdefault(row["id"], {})["ambiguity"] = [
                float(v) for v in builder.ambiguity(row["text"], lookup)]
        except Exception as exc:
            record(failures, row["id"], "ambiguity", exc)
    save_cache(cache)


def run_morphosyntactic(items, cache, failures, builder):
    if have(cache, items, ["morphosyntacticambiguity"]):
        print("[morphosyntactic] cached")
        return
    import spacy

    print("[morphosyntactic] loading en_core_web_trf")
    nlp = spacy.load("en_core_web_trf")
    for _, row in items.iterrows():
        try:
            cache.setdefault(row["id"], {})["morphosyntacticambiguity"] = [
                float(v) for v in builder.morphosyntactic(row["text"], nlp)]
        except Exception as exc:
            record(failures, row["id"], "morphosyntactic", exc)
    save_cache(cache)


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("numpy", "pandas", "torch", "transformers", "tsfresh", "spacy",
                "gensim", "nltk"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    parser.add_argument("--fresh", action="store_true", help="ignore cached series")
    args = parser.parse_args()

    t0 = time.time()
    items = load_items()
    cache = load_cache(args.fresh)
    failures: list = []
    builder = T.SeriesBuilder(device=args.device)
    print(f"{len(items)} items, device {builder.device}")

    run_prefix_groups(items, cache, failures, builder)
    run_ambiguity(items, cache, failures, builder)
    run_morphosyntactic(items, cache, failures, builder)

    # numeric proxy features
    expected = T.expected_columns(include_llama=False)
    rows = []
    for _, row in items.iterrows():
        series = cache.get(row["id"], {})
        missing = [n for n in T.SERIES_NO_LLAMA if n not in series]
        if missing:
            failures.append({"id": row["id"], "group": "features",
                             "error": f"missing series: {missing}"})
            continue
        try:
            feats = T.build_features(series, include_llama=False,
                                     posneg_source="sentiment")
            rows.append({"id": row["id"], "community": row["community"], **feats})
        except Exception as exc:
            record(failures, row["id"], "features", exc)

    frame = pd.DataFrame(rows)
    feat_cols = [c for c in frame.columns if c not in ("id", "community")]
    nonfinite = []
    if len(frame):
        FEATURES_OUT.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(FEATURES_OUT, index=False)
        values = frame[feat_cols].to_numpy(dtype=float)
        for (r, c) in zip(*np.where(~np.isfinite(values))):
            col, val = feat_cols[c], values[r, c]
            nonfinite.append({
                "id": frame.iloc[r]["id"], "column": col, "value": str(val),
                "expected": bool(np.isnan(val) and col in T.EXPECTED_NAN_COLUMNS),
            })

    checks = {
        "all_20_items_have_features": len(frame) == 20,
        "no_exceptions": not failures,
        "column_set_matches_notebook_layout": feat_cols == expected,
        "no_unexpected_nan_or_inf": not any(not n["expected"] for n in nonfinite),
    }
    passed = all(checks.values())
    theory = {t: len(c) for t, c in T.theory_columns(False).items()}
    lengths = [len(cache[i]["negativity"]) for i in items["id"]
               if "negativity" in cache.get(i, {})]
    report = {
        "passed": passed,
        "checks": checks,
        "items": len(frame),
        "seed": SEED,
        "device": builder.device,
        "llama_skipped": True,
        "n_feature_columns": len(feat_cols),
        "feature_columns_per_theory": theory,
        "series_length_min_max": [min(lengths), max(lengths)] if lengths else None,
        "failures": failures,
        "nan_in_columns_the_authors_also_have_nan": sum(n["expected"] for n in nonfinite),
        "unexpected_nonfinite": [n for n in nonfinite if not n["expected"]],
        "deviations_from_notebook": T.DEVIATIONS,
        "versions": versions(),
        "seconds": round(time.time() - t0, 1),
        "communities": {c: int(n) for c, n in
                        items["community"].value_counts().sort_index().items()},
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== THInC B1 ===")
    for name, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    print(f"features: {len(frame)} rows x {len(feat_cols)} columns -> {FEATURES_OUT}")
    print(f"report:   {REPORT_OUT}")
    if passed:
        print("\nPASS: write 'THInC stays in' in TASKS.md section 4 and tick B1.")
    else:
        print("\nNOT PASSED: see failures in the report. If it can't be fixed in "
              "reasonable time, write the one-paragraph failure note and announce "
              "the fallback.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
