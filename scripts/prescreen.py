"""Score every cleaned comment for "likely trying to be funny".

Two signals, as in the proposal:
  * marker  - laughter / joke markers in the text (free, instant)
  * llm     - an LLM's yes/no on "is the author trying to be funny?"

The scores are only used to choose which comments get sampled. They never
become labels, and annotators never see them.

Output: data/prescreen/<community>.csv  (id, marker, llm)
LLM answers are cached there, so re-running only calls the API for new ids.

Usage (repo root, .venv active):
  python scripts/prescreen.py --markers-only                  # no API needed
  python scripts/prescreen.py --provider gemini --model <id> --delay 6
                                  # free tier; needs GEMINI_API_KEY in .env
  python scripts/prescreen.py --provider ollama --model qwen3.5:9b
                                  # free, local; needs Ollama running
  python scripts/prescreen.py --provider anthropic            # ANTHROPIC_API_KEY
  python scripts/prescreen.py --provider openai               # OPENAI_API_KEY

Keys are read from the environment or from a .env file in the repo root.

Use a different model family here from the zero-shot detector, so the
detector is not tested on comments its own model picked.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

CLEAN_DIR = Path("data/clean")
OUT_DIR = Path("data/prescreen")

# r/Jokes is labelled in full, so it is not pre-screened
COMMUNITIES = ["leagueoflegends", "dota2", "tf2", "funny"]

MARKER_RE = re.compile(
    r"\b(?:lo+l+|lmf?ao+|rofl|ha(?:ha)+h?|he(?:he)+|xd+|kek|kappa|4head|pun intended)\b"
)

BATCH = 25
PROMPT = """Below are {n} Reddit comments from r/{sub} (February 2016). They are \
lowercased with punctuation removed. For each one, answer 1 if the author is \
plausibly trying to be funny (jokes, sarcasm, puns, ironic exaggeration, memes), \
otherwise 0. Reply with only a JSON list of {n} integers, in order.

{items}"""


def marker_flags(texts: pd.Series) -> pd.Series:
    return texts.str.contains(MARKER_RE).astype(int)


def load_dotenv(path: Path = Path(".env")):
    """Minimal .env reader: KEY=value lines, no extra package needed."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def make_client(provider: str, model: str):
    if provider == "gemini":
        from google import genai  # pip install google-genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

        def ask(prompt):
            return client.models.generate_content(model=model, contents=prompt).text
    elif provider == "ollama":
        import requests  # Ollama serves a local HTTP API on port 11434

        def ask(prompt):
            r = requests.post("http://localhost:11434/api/chat", timeout=600, json={
                "model": model, "stream": False, "think": False,
                "messages": [{"role": "user", "content": prompt}],
            })
            r.raise_for_status()
            return r.json()["message"]["content"]
    elif provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()

        def ask(prompt):
            r = client.messages.create(model=model, max_tokens=300,
                                       messages=[{"role": "user", "content": prompt}])
            return r.content[0].text
    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI()

        def ask(prompt):
            r = client.chat.completions.create(model=model,
                                               messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content
    else:
        raise ValueError(provider)
    return ask


def llm_flags(df: pd.DataFrame, sub: str, ask, delay: float = 0) -> list:
    out = []
    for start in range(0, len(df), BATCH):
        chunk = df["text"].iloc[start:start + BATCH].tolist()
        items = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(chunk))
        for attempt in range(3):
            try:
                reply = ask(PROMPT.format(n=len(chunk), sub=sub, items=items))
            except Exception as e:  # rate limit or network hiccup: wait, retry
                print(f"\n  API error ({e.__class__.__name__}); retrying in 30 s")
                time.sleep(30)
                continue
            finally:
                time.sleep(delay)
            try:
                answers = json.loads(reply[reply.index("["): reply.rindex("]") + 1])
                if len(answers) == len(chunk):
                    out += [int(a) for a in answers]
                    break
            except ValueError:
                pass
        else:
            print(f"  batch at {start} failed 3 times; left unscored")
            out += [None] * len(chunk)
        print(f"  {min(start + BATCH, len(df))}/{len(df)}", end="\r")
    print()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markers-only", action="store_true")
    ap.add_argument("--provider", choices=["gemini", "ollama", "anthropic", "openai"],
                    default="gemini")
    ap.add_argument("--model", default=os.environ.get("PRESCREEN_MODEL"),
                    help="exact model id, e.g. from Google AI Studio or `ollama list`")
    ap.add_argument("--delay", type=float, default=0,
                    help="seconds to wait between calls (free-tier rate limits)")
    args = ap.parse_args()
    load_dotenv()
    if not args.markers_only and not args.model:
        ap.error("--model is required (or set PRESCREEN_MODEL in .env)")

    ask = None if args.markers_only else make_client(args.provider, args.model)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name in COMMUNITIES:
        df = pd.read_csv(CLEAN_DIR / f"{name}.csv")
        df = df[df["kind"] == "comment"].reset_index(drop=True)
        df["marker"] = marker_flags(df["text"])

        path = OUT_DIR / f"{name}.csv"
        cached = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["id", "llm"])
        df = df.merge(cached[["id", "llm"]], on="id", how="left")

        if ask is not None:
            todo = df["llm"].isna()
            if todo.any():
                print(f"{name}: asking the LLM about {todo.sum()} comments")
                df.loc[todo, "llm"] = llm_flags(df[todo], df["subreddit"].iloc[0], ask, args.delay)

        df[["id", "marker", "llm"]].to_csv(path, index=False)
        print(f"{name:<16}{len(df):>6} comments  marker {df['marker'].mean():.0%}"
              f"  llm {df['llm'].mean():.0%}  -> {path}")


if __name__ == "__main__":
    main()