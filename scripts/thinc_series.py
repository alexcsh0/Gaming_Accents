"""Compute and cache the 13 THInC time series for many texts (B2, B3, B4).

`compute_series(items, cache_path)` fills a pickle cache {key: {series: float32
array}}. It is resumable: texts that already have a series are skipped, the
cache is checkpointed every few hundred texts, and one model is in memory at a
time. Safe to Ctrl+C and rerun.
"""

import os
import pickle
import time
from pathlib import Path

import numpy as np

import thinc_features as T

CONCEPTNET = Path("data/raw/conceptnet-assertions-5.7.0.csv.gz")
GLOVE_LOCAL = Path("data/raw/glove-twitter-25.gz")


def load_cache(path) -> dict:
    path = Path(path)
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    return {}


def save_cache(cache: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(cache, fh, protocol=4)
    os.replace(tmp, path)  # atomic: a crash mid-save cannot corrupt the cache


def load_glove():
    """glove-twitter-25: local file first, then gensim's downloader."""
    if GLOVE_LOCAL.exists():
        from gensim.models import KeyedVectors

        return KeyedVectors.load_word2vec_format(str(GLOVE_LOCAL), binary=False)
    import gensim.downloader as api

    return api.load("glove-twitter-25")


def _progress(log, label, i, n, t0):
    elapsed = time.time() - t0
    eta = elapsed / i * (n - i)
    log(f"  [{label}] {i}/{n}  {elapsed/60:.1f} min elapsed, ~{eta/60:.1f} min left")


def compute_series(items: dict, cache_path, device=None, limit=None,
                   checkpoint_every=200, log=print):
    """items: {key: text}. Returns (cache, failures {key: {group: error}})."""
    cache = load_cache(cache_path)
    failures: dict = {}
    keys = list(items)[:limit] if limit else list(items)

    def pending(names):
        return [k for k in keys if not all(n in cache.get(k, {}) for n in names)]

    def run(label, names, todo, fn, release=None):
        if not todo:
            log(f"[{label}] cached")
            return
        log(f"[{label}] {len(todo)} texts to do")
        t0 = time.time()
        for i, k in enumerate(todo, 1):
            try:
                for name, series in fn(items[k]).items():
                    cache.setdefault(k, {})[name] = np.asarray(series, dtype=np.float32)
            except Exception as exc:  # keep going; failures are reported at the end
                failures.setdefault(k, {})[label] = f"{exc.__class__.__name__}: {exc}"
            if i % checkpoint_every == 0:
                save_cache(cache, cache_path)
                _progress(log, label, i, len(todo), t0)
        if release:
            release()
        save_cache(cache, cache_path)

    builder = T.SeriesBuilder(device=device)
    log(f"{len(keys)} texts, device {builder.device}, cache {cache_path}")

    # 1) the seven Hugging Face groups, one model in memory at a time
    for group, (_, _, class_map) in T.PREFIX_MODELS.items():
        run(group, list(class_map), pending(class_map),
            lambda text, g=group: builder.prefix_group(g, text),
            release=lambda g=group: builder.release(g))

    # 2) ambiguity (ConceptNet + GloVe)
    todo = pending(["ambiguity"])
    if todo:
        import nltk

        for pkg in ("punkt", "punkt_tab", "wordnet", "stopwords", "omw-1.4"):
            nltk.download(pkg, quiet=True)
        words = set()
        for k in todo:
            words |= T.ambiguity_words(items[k])
        log(f"[ambiguity] streaming ConceptNet for {len(words)} words ...")
        edges = T.load_conceptnet_subset(CONCEPTNET, words)
        lookup = T.make_ambiguity_lookup(edges, load_glove())
        run("ambiguity", ["ambiguity"], todo,
            lambda text: {"ambiguity": builder.ambiguity(text, lookup)})
    else:
        log("[ambiguity] cached")

    # 3) morphosyntactic ambiguity (spaCy)
    todo = pending(["morphosyntacticambiguity"])
    if todo:
        import spacy

        nlp = spacy.load("en_core_web_trf")
        run("morphosyntactic", ["morphosyntacticambiguity"], todo,
            lambda text: {"morphosyntacticambiguity": builder.morphosyntactic(text, nlp)})
    else:
        log("[morphosyntactic] cached")

    return cache, failures
