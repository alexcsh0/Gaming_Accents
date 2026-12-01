"""Extra tables for the accent analysis (task C4), on top of evaluate.py.

1. human_f1      How well the annotators match each other on the 250 shared
                 items, as F1 on the humorous class, next to each detector's F1
                 on the same items against the majority label. Pairwise F1
                 between two annotators is symmetric (2|A and B| / (|A| + |B|)),
                 so it needs no choice of which annotator is "gold". It is a
                 rough ceiling: a detector can't be expected to match the gold
                 labels much better than the annotators match each other.
2. gloss_effects What the gloss does to the predictions: share predicted
                 funny with plain vs glossed text, and how many predictions
                 changed, split by in-group status and by whether the comment
                 got a gloss at all. Comments with an empty gloss were sent with
                 identical text in both conditions, so any change there is
                 run-to-run noise, not an effect of the gloss.
3. error_pool    Gaming comments that all three detectors got wrong on plain
                 text, with the gold labels and the gloss, to pick error
                 examples from.

Inputs:  data/final/testset.csv, labels/sheet_*.csv, data/gloss/glosses.csv,
         predictions/{thinc,roberta,llm}.csv
Outputs: results/human_f1.{csv,md}, results/gloss_effects.{csv,md},
         results/error_pool.csv

Usage (repo root):
  python scripts/accent.py
"""

import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import DETECTORS, GAMING, POOLED, REDDIT, f1  # noqa: E402
from report import write_table  # noqa: E402

TESTSET = Path("data/final/testset.csv")
LABEL_DIR = Path("labels")
GLOSS_PATH = Path("data/gloss/glosses.csv")
PRED_DIR = Path("predictions")
OUT_DIR = Path("results")


def load_preds() -> pd.DataFrame:
    """One row per (id, condition) with a pred_<detector> column for each detector."""
    out = None
    for d in DETECTORS:
        p = pd.read_csv(PRED_DIR / f"{d}.csv", dtype={"id": str})
        p = p[p["testset"] != "hahackathon"][["id", "condition", "pred"]]
        p = p.rename(columns={"pred": f"pred_{d}"})
        out = p if out is None else out.merge(p, on=["id", "condition"], how="outer")
    return out


def shared_labels() -> pd.DataFrame:
    """funny label of every annotator on the items all three labelled (wide)."""
    frames = []
    for path in sorted(LABEL_DIR.glob("sheet_*.csv")):
        s = pd.read_csv(path, dtype={"id": str})
        frames.append(s[["id", "funny"]].assign(annotator=path.stem[len("sheet_"):]))
    wide = pd.concat(frames).pivot(index="id", columns="annotator", values="funny")
    return wide.dropna().astype(int)


def human_f1_table(gold: pd.DataFrame, plain: pd.DataFrame) -> pd.DataFrame:
    wide = shared_labels()
    people = list(wide.columns)
    shared = gold.set_index("id").loc[wide.index].join(wide)
    shared = shared.join(plain.set_index("id"))
    rows = []
    for comm in REDDIT + [POOLED]:
        g = shared[shared["community"].isin(GAMING if comm == POOLED else [comm])]
        pair_f1 = [f1(g[a].values, g[b].values) for a, b in combinations(people, 2)]
        row = {"community": comm, "n": len(g), "humorous": int(g["funny"].sum()),
               "human_pair_f1_mean": sum(pair_f1) / len(pair_f1),
               "human_pair_f1_min": min(pair_f1), "human_pair_f1_max": max(pair_f1)}
        for d in DETECTORS:
            row[f"{d}_f1"] = f1(g["funny"].values, g[f"pred_{d}"].values)
        rows.append(row)
    return pd.DataFrame(rows)


def gloss_effects_table(gold: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    gloss = pd.read_csv(GLOSS_PATH, dtype={"id": str}, keep_default_na=False)
    items = gold[gold["community"].isin(GAMING)].merge(gloss[["id", "gloss"]], on="id")
    items["has_gloss"] = items["gloss"] != ""
    wide = preds.pivot(index="id", columns="condition")
    rows = []
    for d in DETECTORS:
        plain = wide[(f"pred_{d}", "plain")]
        glossed = wide[(f"pred_{d}", "gloss")]
        for ingroup in (1, 0):
            for has in (True, False):
                g = items[(items["ingroup"] == ingroup) & (items["has_gloss"] == has)]
                p, q = plain.loc[g["id"]], glossed.loc[g["id"]]
                y = g.set_index("id")["funny"]
                rows.append({
                    "detector": d, "subset": "ingroup" if ingroup else "not ingroup",
                    "gloss": "non-empty" if has else "empty (same text)", "n": len(g),
                    "humorous": int(y.sum()),
                    "pred_funny_plain": p.mean(), "pred_funny_gloss": q.mean(),
                    "precision_plain": y[p == 1].mean(), "precision_gloss": y[q == 1].mean(),
                    "recall_plain": p[y == 1].mean(), "recall_gloss": q[y == 1].mean(),
                    "changed": int((p != q).sum()),
                    "changed_to_funny": int(((p == 0) & (q == 1)).sum()),
                    "changed_to_not": int(((p == 1) & (q == 0)).sum()),
                })
    return pd.DataFrame(rows)


def error_pool(gold: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    gloss = pd.read_csv(GLOSS_PATH, dtype={"id": str}, keep_default_na=False)
    plain = preds[preds["condition"] == "plain"].drop(columns="condition")
    df = gold[gold["community"].isin(GAMING)].merge(plain, on="id").merge(
        gloss[["id", "gloss"]], on="id", how="left")
    cols = [f"pred_{d}" for d in DETECTORS]
    wrong = df[(df[cols].ne(df["funny"], axis=0)).all(axis=1)].copy()
    wrong["error"] = wrong["funny"].map({1: "false negative", 0: "false positive"})
    keep = ["community", "error", "ingroup", "half", "n_labels", "id", "text", "gloss"]
    return wrong[keep].sort_values(["community", "error", "ingroup", "id"])


def main():
    gold = pd.read_csv(TESTSET, dtype={"id": str})
    preds = load_preds()
    plain = preds[preds["condition"] == "plain"].drop(columns="condition")

    human = human_f1_table(gold, plain)
    write_table(human, OUT_DIR / "human_f1",
                "Human agreement as F1, next to the detectors (250 shared items)",
                "human_pair_f1: F1 on the humorous class between two annotators, for each "
                "of the three pairs (symmetric, so no annotator is treated as gold). "
                "Detector columns: F1 against the majority label on the same items. "
                "50 items per community; read the pooled row first.")

    effects = gloss_effects_table(gold, preds)
    write_table(effects, OUT_DIR / "gloss_effects",
                "What the gloss does to the predictions (900 gaming comments)",
                "pred_funny: share of comments predicted funny. Comments with an empty "
                "gloss were sent with identical text in both conditions, so changes there "
                "are run-to-run noise (only the zero-shot LLM is not deterministic).")

    pool = error_pool(gold, preds)
    pool.to_csv(OUT_DIR / "error_pool.csv", index=False)

    print((OUT_DIR / "human_f1.md").read_text())
    print((OUT_DIR / "gloss_effects.md").read_text())
    print(f"{len(pool)} gaming comments wrong for all three detectors -> {OUT_DIR / 'error_pool.csv'}")
    print(pool.groupby(["community", "error", "ingroup"]).size().to_string())


if __name__ == "__main__":
    main()
