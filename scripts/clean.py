"""Clean the linanqiu/reddit-dataset CSVs into one tidy file per community.
 
Input:  data/raw/reddit/<file>.csv   (no header; ~50 copies of every row)
Output: data/clean/<name>.csv        (one row per unique comment, no usernames)
 
Run from the repo root:  python scripts/clean.py
  --counts-only   print the row count after each step and save them to
                  data/clean/cleaning_counts.csv, without rewriting the
                  cleaned files (for the report's data section)
"""
 
import re
import sys
from pathlib import Path
 
import pandas as pd
 
RAW_DIR = Path("data/raw/reddit")
OUT_DIR = Path("data/clean")
 
# community name -> raw file
COMMUNITIES = {
    "leagueoflegends": "gaming_leagueoflegends.csv",
    "dota2": "gaming_dota2.csv",
    "tf2": "gaming_tf2.csv",
    "jokes": "humor_jokes.csv",
    "funny": "humor_funny.csv",
}
 
# The raw files have no header row; names follow the repo's headers.txt
COLUMNS = [
    "text",                  # 0  lowercased, punctuation stripped
    "id",                    # 1  comment id (7 chars) or post id (6 chars)
    "subreddit",             # 2
    "category",              # 3  e.g. "gaming"
    "created_utc",           # 4  unix time
    "author",                # 5  dropped before saving
    "score",                 # 6  upvotes
    "downs",                 # 7  always 0
    "author_link_karma",     # 8
    "author_comment_karma",  # 9
    "author_gold",           # 10
]
 
MIN_WORDS, MAX_WORDS = 6, 35
 
# Links survive punctuation stripping as words: "https www youtube com watch ..."
LINK_RE = re.compile(r"\b(?:https?|www|com|org|net|imgur|youtube|youtu|gfycat|twitch)\b")
DELETED = {"deleted", "removed"}
BOT_TEXT_RE = re.compile(r"\bi am a bot\b|\bthis action was performed automatically\b")
 
 
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = df.iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS[: df.shape[1]]
    return df
 
 
STAGE_COUNTS = {}


def clean(df: pd.DataFrame, name: str) -> pd.DataFrame:
    counts = {"rows": len(df)}
    STAGE_COUNTS[name] = counts
 
    # 1. One row per id, then one row per text (keep the highest-scored copy)
    df = df.drop_duplicates(subset="id")
    counts["unique ids"] = len(df)
 
    df["text"] = df["text"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df = df.sort_values("score", ascending=False).drop_duplicates(subset="text")
    counts["unique texts"] = len(df)
 
    # 2. Drop deleted/removed, bots and links
    df = df[~df["text"].isin(DELETED) & (df["text"] != "nan")]
    author = df["author"].astype(str).str.lower()
    is_bot = (author == "automoderator") | author.str.endswith("bot") | df["text"].str.contains(BOT_TEXT_RE)
    df = df[~is_bot]
    df = df[~df["text"].str.contains(LINK_RE)].copy()
    counts["after deleted/bot/link filter"] = len(df)
 
    # 3. Length filter
    df["n_words"] = df["text"].str.split().str.len()
    df = df[df["n_words"].between(MIN_WORDS, MAX_WORDS)].copy()
    counts[f"{MIN_WORDS}-{MAX_WORDS} words"] = len(df)
 
    # 4. Tag comments vs. posts (Feb 2016 comment ids are 7 chars, post ids 6)
    df["kind"] = df["id"].astype(str).str.len().map({7: "comment", 6: "post"}).fillna("other")
 
    print(f"\n== {name}")
    for k, v in counts.items():
        print(f"  {k:<32}{v:>8}")
    print("  kinds:", df["kind"].value_counts().to_dict())
    counts["comments (kind = comment)"] = int((df["kind"] == "comment").sum())
 
    # Usernames are never saved (ethics note in the proposal)
    keep = ["id", "kind", "subreddit", "text", "n_words", "score", "created_utc"]
    df = df[keep].astype({"n_words": int, "score": int, "created_utc": int})
    return df.sort_values("id").reset_index(drop=True)
 
 
def main():
    counts_only = "--counts-only" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, filename in COMMUNITIES.items():
        path = RAW_DIR / filename
        if not path.exists():
            print(f"\n== {name}: missing {path}, skipped")
            continue
        out = clean(load(path), name)
        if counts_only:
            continue
        out.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"  saved {OUT_DIR / f'{name}.csv'}")
    if counts_only and STAGE_COUNTS:
        table = pd.DataFrame(STAGE_COUNTS)
        table.index.name = "step"
        table.to_csv(OUT_DIR / "cleaning_counts.csv")
        print(f"\nstep counts -> {OUT_DIR / 'cleaning_counts.csv'} (cleaned files not touched)")
 
 
if __name__ == "__main__":
    main()