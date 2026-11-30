"""Small helper: write a results table as .csv and as a Markdown copy for the report."""

from pathlib import Path

import pandas as pd


def _cell(x) -> str:
    if hasattr(x, "item") and not isinstance(x, str):
        x = x.item()                       # numpy scalar -> Python
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        if x != x:
            return "n/a"
        if x.is_integer() and abs(x) >= 1:
            return str(int(x))
        return f"{x:.3f}"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return str(x)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_cell(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_table(df: pd.DataFrame, stem: Path, title: str, note: str = "") -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    md = f"### {title}\n\n{to_markdown(df)}\n"
    if note:
        md += f"\n{note}\n"
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
