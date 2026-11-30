"""Build every results table from the gold test set and the prediction files (task A3).

Inputs (formats in TASKS.md section 3):
  data/final/testset.csv              gold labels for the five Reddit test sets
  data/clean/hahackathon_test.csv     HaHackathon test set (gold column is_humor)
  predictions/<detector>.csv          testset, id, condition, score, pred
  predictions/thinc_theories.csv      testset, id, condition, incongruity, surprise,
                                      superiority, relief   (optional)

Outputs in results/ (each as .csv plus a .md copy for the report):
  gap.csv            F1 (humorous class) with 95% bootstrap CI, for every detector and
                     test set, with n, humour base rate, the F1 of "call everything a
                     joke", and the gap from HaHackathon with its own CI
  gap_random.csv     robustness: the random half of each sampled set only (D2)
  gap_no_unsure.csv  robustness: items nobody marked unsure
  gap_unanimous.csv  robustness: only shared items all three annotators gave the same
                     `funny` label (needs labels/sheet_*.csv; small, see few_humorous)
  ingroup.csv        F1 on ingroup = 1 vs ingroup = 0 per detector and gaming community
  gloss.csv          plain vs gloss F1 on in-group items (paired bootstrap), and the
                     same on non-in-group items as a placebo control
  theories.csv       F1 of each THInC theory classifier on each test set

Bootstrap: 10,000 resamples by default; items are resampled within each test set
(and within each community for the pooled gaming row). Differences between two
test sets use independent resamples; plain vs gloss uses paired resamples (the
same items for both conditions).

Usage (repo root):
  python scripts/evaluate.py                 # real data
  python scripts/evaluate.py --self-test     # dummy data in a temp folder + asserts
  python scripts/evaluate.py --boot 1000     # faster, for checking only
"""

import argparse
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import write_table  # noqa: E402

DETECTORS = ["thinc", "roberta", "llm"]
THEORIES = ["incongruity", "surprise", "superiority", "relief"]
GAMING = ["leagueoflegends", "dota2", "tf2"]
REDDIT = ["jokes", "funny"] + GAMING
HH = "hahackathon"
HH_SHORT = "hahackathon_6to35"     # HaHackathon items with 6-35 words, like the Reddit sets
POOLED = "gaming_pooled"
ORDER = [HH, HH_SHORT] + REDDIT + [POOLED]
MIN_HUMOROUS = 20                  # flag cells with fewer humorous items than this
SEED = 419


# ---------------------------------------------------------------- metrics

def f1(y, p) -> float:
    """F1 of the humorous class. 0 when there are no true positives."""
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp = np.sum(y & p)
    denom = 2 * tp + np.sum(~y & p) + np.sum(y & ~p)
    return float(2 * tp / denom) if tp else 0.0


def all_joke_f1(y) -> float:
    """F1 of the baseline that labels every item a joke: 2b / (1 + b)."""
    b = float(np.mean(y))
    return 2 * b / (1 + b) if b else 0.0


def rng_for(*key) -> np.random.Generator:
    """A reproducible generator per table cell, independent of run order."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, key)).encode())])


def boot_f1(strata, n_boot: int, rng: np.random.Generator, chunk: int = 1000) -> np.ndarray:
    """Bootstrap F1 for one or more prediction columns.

    strata: list of (y, P) with y shape (n,) and P shape (n, k). Items are resampled
    within each stratum; all k columns use the same resampled items (paired).
    Returns an array of shape (n_boot, k).
    """
    k = strata[0][1].shape[1]
    tp = np.zeros((n_boot, k))
    fp = np.zeros((n_boot, k))
    fn = np.zeros((n_boot, k))
    for y, P in strata:
        y = np.asarray(y, bool)
        P = np.asarray(P, bool)
        n = len(y)
        if n == 0:
            continue
        for start in range(0, n_boot, chunk):
            stop = min(start + chunk, n_boot)
            idx = rng.integers(0, n, size=(stop - start, n))
            yb = y[idx]                                    # (b, n)
            for j in range(k):
                pb = P[:, j][idx]
                tp[start:stop, j] += np.sum(yb & pb, axis=1)
                fp[start:stop, j] += np.sum(~yb & pb, axis=1)
                fn[start:stop, j] += np.sum(yb & ~pb, axis=1)
    denom = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(tp > 0, 2 * tp / np.where(denom == 0, 1, denom), 0.0)
    return out


def ci(draws: np.ndarray):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------- loading

def load_gold(testset_path: Path, hh_path: Path) -> dict:
    """testset name -> DataFrame(id, y, community, half, ingroup, unsure)."""
    if not testset_path.exists():
        sys.exit(f"Missing {testset_path}. Run scripts/finalize.py first.")
    gold = pd.read_csv(testset_path, dtype={"id": str})
    need = {"id", "community", "half", "funny", "ingroup", "unsure"}
    if need - set(gold.columns):
        sys.exit(f"{testset_path} is missing columns {sorted(need - set(gold.columns))}")
    if gold[["funny", "ingroup"]].isna().any().any():
        sys.exit(f"{testset_path} has blank labels")
    gold = gold.rename(columns={"funny": "y"})
    sets = {c: gold[gold["community"] == c].reset_index(drop=True) for c in REDDIT}

    hh = pd.read_csv(hh_path, dtype={"id": str})
    hh = pd.DataFrame({"id": hh["id"], "y": hh["is_humor"].astype(int),
                       "community": HH, "half": "full", "ingroup": 0, "unsure": 0,
                       "n_words": hh["text"].astype(str).str.split().str.len()})
    sets[HH] = hh
    sets[HH_SHORT] = hh[hh["n_words"].between(6, 35)].reset_index(drop=True)
    for name, df in sets.items():
        if len(df) == 0:
            sys.exit(f"Test set {name} is empty")
    return sets


def load_predictions(pred_dir: Path, detectors) -> dict:
    preds = {}
    for det in detectors:
        path = pred_dir / f"{det}.csv"
        if not path.exists():
            print(f"NOTE: {path} not found; {det} is left out of every table.")
            continue
        df = pd.read_csv(path, dtype={"id": str})
        need = {"testset", "id", "condition", "pred"}
        if need - set(df.columns):
            sys.exit(f"{path} is missing columns {sorted(need - set(df.columns))}")
        if not df["pred"].isin([0, 1]).all():
            sys.exit(f"{path}: pred must be 0 or 1 in every row")
        dup = df.duplicated(["testset", "id", "condition"])
        if dup.any():
            sys.exit(f"{path}: {dup.sum()} duplicated (testset, id, condition) rows")
        preds[det] = df
    return preds


def aligned(preds: pd.DataFrame, name: str, testset: str, condition: str,
            ids: pd.Series, column: str = "pred", threshold: float = None) -> np.ndarray:
    """Predictions in the order of `ids`. Fails loudly if any id is missing."""
    hh_like = HH if testset == HH_SHORT else testset
    sub = preds[(preds["testset"] == hh_like) & (preds["condition"] == condition)]
    sub = sub.set_index("id")[column]
    missing = ids[~ids.isin(sub.index)]
    if len(missing):
        raise SystemExit(f"ERROR: {name} has no '{condition}' prediction for {len(missing)} "
                         f"labelled {hh_like} item(s), e.g. {list(missing[:5])}")
    vals = sub.loc[ids].to_numpy(dtype=float)
    if threshold is not None:
        return (vals >= threshold).astype(int)
    return vals.astype(int)


# ---------------------------------------------------------------- tables

def f1_row(strata, n_boot, key):
    """Point F1, CI and draws for a list of (y, p) strata (p is 1-D)."""
    y = np.concatenate([s[0] for s in strata])
    p = np.concatenate([s[1] for s in strata])
    draws = boot_f1([(s[0], np.asarray(s[1])[:, None]) for s in strata],
                    n_boot, rng_for(*key))[:, 0]
    return f1(y, p), draws, y


def unanimous_ids(label_dir: Path) -> set:
    """Ids of items labelled by 3+ annotators who all gave the same `funny` label."""
    from finalize import load_sheets, is_skip
    if not list(label_dir.glob("sheet_*.csv")):
        return None
    sh = load_sheets(label_dir)
    sh = sh[~is_skip(sh["notes"]) & sh["funny"].str.strip().isin(["0", "1"])]
    g = sh.groupby("id")["funny"].agg(["size", "nunique"])
    return set(g[(g["size"] >= 3) & (g["nunique"] == 1)].index)


def gap_table(sets, preds, n_boot, subset=None, keep_ids=None):
    """subset: None (full set), 'random', 'no_unsure' or 'unanimous' (uses keep_ids)."""
    rows = []
    for det, P in preds.items():
        hh_draws = None
        hh_f1 = None
        for name in ORDER:
            members = GAMING if name == POOLED else [name]
            strata = []
            for m in members:
                df = sets[m]
                if subset == "random" and m in REDDIT and (df["half"] == "random").any():
                    df = df[df["half"] == "random"]
                if subset == "no_unsure" and m in REDDIT:
                    df = df[df["unsure"] == 0]
                if subset == "unanimous" and m in REDDIT:
                    df = df[df["id"].isin(keep_ids)]
                df = df.reset_index(drop=True)
                strata.append((df["y"].to_numpy(), aligned(P, det, m, "plain", df["id"])))
            point, draws, y = f1_row(strata, n_boot, ("gap", subset, det, name))
            lo, hi = ci(draws)
            row = {"detector": det, "testset": name, "n": len(y),
                   "humorous": int(y.sum()), "base_rate": round(float(y.mean()), 3),
                   "f1": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                   "all_joke_f1": round(all_joke_f1(y), 4)}
            if name == HH:
                hh_f1, hh_draws = point, draws
                row.update(gap=np.nan, gap_ci_low=np.nan, gap_ci_high=np.nan)
            else:
                d = draws - hh_draws          # independent resamples of the two sets
                glo, ghi = ci(d)
                row.update(gap=round(point - hh_f1, 4), gap_ci_low=round(glo, 4),
                           gap_ci_high=round(ghi, 4))
            row["few_humorous"] = bool(y.sum() < MIN_HUMOROUS)
            rows.append(row)
    return pd.DataFrame(rows)


def ingroup_table(sets, preds, n_boot):
    rows = []
    for det, P in preds.items():
        for name in GAMING + [POOLED]:
            members = GAMING if name == POOLED else [name]
            out = {"detector": det, "community": name}
            draws = {}
            for flag, tag in [(1, "in"), (0, "out")]:
                strata = []
                for m in members:
                    df = sets[m][sets[m]["ingroup"] == flag].reset_index(drop=True)
                    strata.append((df["y"].to_numpy(), aligned(P, det, m, "plain", df["id"])))
                point, d, y = f1_row(strata, n_boot, ("ingroup", det, name, flag))
                lo, hi = ci(d)
                draws[tag] = d
                out.update({f"n_{tag}": len(y), f"humorous_{tag}": int(y.sum()),
                            f"f1_{tag}": round(point, 4), f"ci_low_{tag}": round(lo, 4),
                            f"ci_high_{tag}": round(hi, 4)})
            diff = draws["in"] - draws["out"]
            dlo, dhi = ci(diff)
            out.update({"diff_in_minus_out": round(out["f1_in"] - out["f1_out"], 4),
                        "diff_ci_low": round(dlo, 4), "diff_ci_high": round(dhi, 4),
                        "few_humorous": bool(min(out["humorous_in"], out["humorous_out"])
                                             < MIN_HUMOROUS)})
            rows.append(out)
    return pd.DataFrame(rows)


def gloss_table(sets, preds, n_boot):
    rows = []
    for det, P in preds.items():
        if not (P["condition"] == "gloss").any():
            print(f"NOTE: {det} has no gloss predictions yet; left out of the gloss table.")
            continue
        for flag, subset in [(1, "ingroup (test)"), (0, "not ingroup (placebo)")]:
            for name in GAMING + [POOLED]:
                members = GAMING if name == POOLED else [name]
                strata = []
                for m in members:
                    df = sets[m][sets[m]["ingroup"] == flag].reset_index(drop=True)
                    plain = aligned(P, det, m, "plain", df["id"])
                    gloss = aligned(P, det, m, "gloss", df["id"])
                    strata.append((df["y"].to_numpy(), np.stack([plain, gloss], axis=1)))
                y = np.concatenate([s[0] for s in strata])
                both = np.concatenate([s[1] for s in strata])
                draws = boot_f1(strata, n_boot, rng_for("gloss", det, name, flag))
                f_plain, f_gloss = f1(y, both[:, 0]), f1(y, both[:, 1])
                p_lo, p_hi = ci(draws[:, 0])
                g_lo, g_hi = ci(draws[:, 1])
                d_lo, d_hi = ci(draws[:, 1] - draws[:, 0])     # paired
                rows.append({
                    "detector": det, "subset": subset, "community": name,
                    "n": len(y), "humorous": int(y.sum()),
                    "f1_plain": round(f_plain, 4), "plain_ci": f"[{p_lo:.3f}, {p_hi:.3f}]",
                    "f1_gloss": round(f_gloss, 4), "gloss_ci": f"[{g_lo:.3f}, {g_hi:.3f}]",
                    "gain": round(f_gloss - f_plain, 4), "gain_ci_low": round(d_lo, 4),
                    "gain_ci_high": round(d_hi, 4),
                    "preds_changed": int((both[:, 0] != both[:, 1]).sum()),
                    "few_humorous": bool(y.sum() < MIN_HUMOROUS)})
    return pd.DataFrame(rows)


def theory_table(sets, pred_dir, n_boot, threshold):
    path = pred_dir / "thinc_theories.csv"
    if not path.exists():
        print(f"NOTE: {path} not found; theories table skipped.")
        return None
    T = pd.read_csv(path, dtype={"id": str})
    missing_cols = set(THEORIES) - set(T.columns)
    if missing_cols:
        sys.exit(f"{path} is missing columns {sorted(missing_cols)}")
    rows = []
    for theory in THEORIES:
        for name in ORDER:
            members = GAMING if name == POOLED else [name]
            strata = [(sets[m]["y"].to_numpy(),
                       aligned(T, f"thinc_theories/{theory}", m, "plain", sets[m]["id"],
                               column=theory, threshold=threshold)) for m in members]
            point, draws, y = f1_row(strata, n_boot, ("theory", theory, name))
            lo, hi = ci(draws)
            rows.append({"theory": theory, "testset": name, "n": len(y),
                         "humorous": int(y.sum()), "f1": round(point, 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "all_joke_f1": round(all_joke_f1(y), 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run

def run(testset, hh, pred_dir, out_dir, n_boot, detectors, theory_threshold,
        label_dir=Path("labels")):
    sets = load_gold(testset, hh)
    preds = load_predictions(pred_dir, detectors)
    if not preds:
        sys.exit(f"No prediction files found in {pred_dir}/")
    print(f"test sets: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
    print(f"detectors: {', '.join(preds)}   bootstrap resamples: {n_boot}")

    b = f"{n_boot:,} bootstrap resamples, 95% percentile CIs."
    tables = {}
    tables["gap"] = gap_table(sets, preds, n_boot)
    write_table(tables["gap"], out_dir / "gap", "Gap table: F1 (humorous class), full test sets",
                f"{b} gap = F1 minus HaHackathon F1 (independent resamples). all_joke_f1 is the "
                f"F1 of labelling every item a joke. {HH_SHORT}: HaHackathon items of 6-35 words.")
    tables["gap_random"] = gap_table(sets, preds, n_boot, subset="random")
    write_table(tables["gap_random"], out_dir / "gap_random",
                "Robustness: random half only",
                f"{b} Pre-screened items removed from the four sampled Reddit sets; r/Jokes is "
                f"a census and HaHackathon is unchanged.")
    tables["gap_no_unsure"] = gap_table(sets, preds, n_boot, subset="no_unsure")
    write_table(tables["gap_no_unsure"], out_dir / "gap_no_unsure",
                "Robustness: unsure items excluded",
                f"{b} Items any annotator marked unsure are removed from the Reddit sets.")
    keep = unanimous_ids(label_dir)
    if keep is None:
        print(f"NOTE: no {label_dir}/sheet_*.csv; unanimous table skipped.")
    else:
        tables["gap_unanimous"] = gap_table(sets, preds, n_boot, subset="unanimous",
                                            keep_ids=keep)
        write_table(tables["gap_unanimous"], out_dir / "gap_unanimous",
                    "Robustness: items all three annotators agreed on",
                    f"{b} Reddit sets restricted to the shared items where all three annotators "
                    f"gave the same funny label; HaHackathon is unchanged. These subsets are "
                    f"small: read the few_humorous flag and the CI widths before the F1s.")
    tables["ingroup"] = ingroup_table(sets, preds, n_boot)
    write_table(tables["ingroup"], out_dir / "ingroup", "In-group split (plain text)",
                f"{b} few_humorous: fewer than {MIN_HUMOROUS} humorous items in a cell.")
    g = gloss_table(sets, preds, n_boot)
    if len(g):
        tables["gloss"] = g
        write_table(g, out_dir / "gloss", "Gloss test: plain vs glossed text",
                    f"{b} gain = gloss F1 minus plain F1 with a paired bootstrap (the same items "
                    f"resampled for both). The 'not ingroup' rows are the placebo control.")
    t = theory_table(sets, pred_dir, n_boot, theory_threshold)
    if t is not None:
        tables["theories"] = t
        write_table(t, out_dir / "theories", "THInC per-theory classifiers",
                    f"{b} Each theory score is thresholded at {theory_threshold}.")
    print(f"wrote {len(tables)} tables to {out_dir}/: {', '.join(tables)}")
    return tables


def self_test(n_boot):
    """Dummy data in the section 3 formats, with hand-checkable answers."""
    # 1. f1 against hand-worked cases and sklearn
    assert f1([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert f1([1, 1, 0, 0], [0, 0, 0, 0]) == 0.0
    assert abs(f1([1, 1, 0, 0], [1, 0, 1, 0]) - 0.5) < 1e-12       # tp1 fp1 fn1
    assert abs(all_joke_f1([1, 0, 0, 0]) - 0.4) < 1e-12           # 2*.25/1.25
    from sklearn.metrics import f1_score
    r = np.random.default_rng(0)
    for _ in range(50):
        y, p = r.integers(0, 2, 200), r.integers(0, 2, 200)
        assert abs(f1(y, p) - f1_score(y, p)) < 1e-12
    # bootstrap of a vectorised F1 matches a slow loop
    y, p = r.integers(0, 2, 60), r.integers(0, 2, 60)
    d = boot_f1([(y, p[:, None])], 200, np.random.default_rng(1))[:, 0]
    g = np.random.default_rng(1)
    slow = [f1(y[i], p[i]) for i in g.integers(0, 60, size=(200, 60))]
    assert np.allclose(d, slow)

    # 2. dummy files
    tmp = Path(tempfile.mkdtemp(prefix="eval_selftest_"))
    rng = np.random.default_rng(7)
    rows = []
    for c in REDDIT:
        n = 296 if c == "jokes" else 300
        for i in range(n):
            half = "census" if c == "jokes" else ("random" if i % 2 else "prescreened")
            rows.append({"id": f"{c[:3]}{i:04d}", "community": c, "half": half,
                         "text": "dummy", "funny": int(rng.random() < 0.5),
                         "ingroup": int(c in GAMING and rng.random() < 0.4),
                         "unsure": int(rng.random() < 0.05), "n_labels": 1})
    gold = pd.DataFrame(rows)
    gold.to_csv(tmp / "testset.csv", index=False)
    hh = pd.DataFrame({"id": [str(9000 + i) for i in range(1000)],
                       "text": ["one two three four five six seven"] * 1000,
                       "is_humor": rng.integers(0, 2, 1000)})
    hh.to_csv(tmp / "hh.csv", index=False)
    truth = pd.concat([gold.rename(columns={"community": "testset"})[["testset", "id", "funny"]],
                       pd.DataFrame({"testset": HH, "id": hh["id"], "funny": hh["is_humor"]})])
    pdir = tmp / "predictions"
    pdir.mkdir()

    def write(det, fn, gloss=True):
        parts = []
        conds = ["plain", "gloss"] if gloss else ["plain"]
        for cond in conds:
            t = truth if cond == "plain" else truth[truth["testset"].isin(GAMING)]
            pr = fn(t)
            parts.append(pd.DataFrame({"testset": t["testset"], "id": t["id"],
                                       "condition": cond, "score": pr.astype(float),
                                       "pred": pr}))
        pd.concat(parts).to_csv(pdir / f"{det}.csv", index=False)

    write("perfect", lambda t: t["funny"].to_numpy())
    write("zero", lambda t: np.zeros(len(t), int))
    write("noisy", lambda t: np.where(rng.random(len(t)) < 0.8, t["funny"], 1 - t["funny"]))
    th = truth.copy()
    tdf = pd.DataFrame({"testset": th["testset"], "id": th["id"], "condition": "plain",
                        "incongruity": th["funny"].astype(float),       # perfect
                        "surprise": 0.0, "superiority": 0.9, "relief": 0.49})
    tdf.to_csv(pdir / "thinc_theories.csv", index=False)

    out = tmp / "results"
    ldir = tmp / "labels"
    ldir.mkdir()
    shared = gold.groupby("community").head(20).copy()       # 20 shared items per set
    for person, flip in [("a", False), ("b", False), ("c", True)]:
        sheet = shared[["id", "community", "text", "funny", "ingroup"]].copy()
        if flip:                                  # c disagrees on every 4th shared item
            sheet.loc[sheet.index[::4], "funny"] = 1 - sheet.loc[sheet.index[::4], "funny"]
        sheet["unsure"], sheet["notes"] = "", ""
        sheet.astype(str).to_csv(ldir / f"sheet_{person}.csv", index=False)
    T = run(tmp / "testset.csv", tmp / "hh.csv", pdir, out, n_boot,
            ["perfect", "zero", "noisy", "missing_detector"], 0.5, ldir)

    gap = T["gap"]
    perf, zero = gap[gap["detector"] == "perfect"], gap[gap["detector"] == "zero"]
    assert (perf["f1"] == 1).all() and (perf["ci_low"] == 1).all() and (perf["ci_high"] == 1).all()
    assert (perf.loc[perf["testset"] != HH, "gap"] == 0).all()
    assert (zero["f1"] == 0).all() and (zero["ci_high"] == 0).all()
    n_jokes = gap.loc[(gap["detector"] == "perfect") & (gap["testset"] == "jokes"), "n"].item()
    assert n_jokes == 296
    rnd = T["gap_random"]
    assert rnd.loc[(rnd["detector"] == "perfect") & (rnd["testset"] == "dota2"), "n"].item() == 150
    assert rnd.loc[(rnd["detector"] == "perfect") & (rnd["testset"] == "jokes"), "n"].item() == 296
    pooled = gap.loc[(gap["detector"] == "noisy") & (gap["testset"] == POOLED)].iloc[0]
    assert pooled["n"] == 900 and pooled["ci_low"] < pooled["f1"] < pooled["ci_high"]
    ig = T["ingroup"]
    assert (ig.loc[ig["detector"] == "perfect", ["f1_in", "f1_out"]] == 1).all().all()
    gl = T["gloss"]
    assert (gl.loc[gl["detector"] == "perfect", "gain"] == 0).all()
    assert (gl.loc[gl["detector"] == "perfect", "gain_ci_high"] == 0).all()
    th = T["theories"]
    assert (th.loc[th["theory"] == "incongruity", "f1"] == 1).all()
    assert (th.loc[th["theory"] == "surprise", "f1"] == 0).all()
    sup = th[th["theory"] == "superiority"]
    assert np.allclose(sup["f1"], sup["all_joke_f1"])                 # 0.9 >= 0.5: all jokes
    assert (th.loc[th["theory"] == "relief", "f1"] == 0).all()        # 0.49 < 0.5
    un = T["gap_unanimous"]
    assert un.loc[(un["detector"] == "perfect") & (un["testset"] == "tf2"), "n"].item() == 15
    assert un.loc[(un["detector"] == "perfect") & (un["testset"] == HH), "n"].item() == 1000
    for stem in ["gap", "gap_random", "gap_no_unsure", "gap_unanimous", "ingroup", "gloss",
                 "theories"]:
        assert (out / f"{stem}.csv").exists() and (out / f"{stem}.md").exists()

    # 3. a prediction file missing a labelled id must fail loudly
    bad = pd.read_csv(pdir / "noisy.csv", dtype={"id": str})
    bad = bad[~((bad["testset"] == "tf2") & (bad["id"] == "tf20007"))]
    bad.to_csv(pdir / "noisy.csv", index=False)
    try:
        run(tmp / "testset.csv", tmp / "hh.csv", pdir, out, 50, ["noisy"], 0.5, ldir)
    except SystemExit as e:
        assert "tf20007" in str(e), e
    else:
        raise AssertionError("a missing labelled id did not fail")
    print(f"\nSELF-TEST PASSED (dummy files in {tmp})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", type=Path, default=Path("data/final/testset.csv"))
    ap.add_argument("--hahackathon", type=Path, default=Path("data/clean/hahackathon_test.csv"))
    ap.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--labels", type=Path, default=Path("labels"),
                    help="folder with sheet_*.csv, for the unanimous-items table")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--detectors", nargs="+", default=DETECTORS)
    ap.add_argument("--theory-threshold", type=float, default=0.5,
                    help="threshold on each THInC theory score (D5: 0.5 or tuned on dev)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(min(args.boot, 2000))
        return
    run(args.testset, args.hahackathon, args.pred_dir, args.out, args.boot,
        args.detectors, args.theory_threshold, args.labels)


if __name__ == "__main__":
    main()
