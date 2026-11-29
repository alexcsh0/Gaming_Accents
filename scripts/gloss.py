"""Write a one-line jargon gloss for every sampled gaming comment.

The gloss defines game- and community-specific terms only (champions,
heroes, items, mechanics, pro players, memes) so an outsider could follow
the comment. It must never explain the comment, say whether it is funny,
or paraphrase it. The detectors then re-read each comment with its gloss
added (condition=gloss) to test whether the "accent" is missing knowledge.

Glosses come from Gemini, not from the zero-shot detector's model, so the
detector never reads its own explanations. Gemini is not a detector, so its
part in drawing the sample does not matter here. We use gemini-3.5-flash,
the larger sibling of the pre-screen's Flash-Lite: in trials Flash-Lite got
community nicknames wrong and drifted into explaining comments.

Input:  data/samples/sample.csv + data/clean/<community>.csv
Output: data/gloss/glosses.csv  (id, community, gloss, text_gloss, model)
        text_gloss = comment + " context " + normalized gloss, or just the
        comment when there is nothing to gloss

Usage (repo root, .venv active, GEMINI_API_KEY in .env):
  python scripts/gloss.py --try 20    # 20 gaming comments from outside the
                                      # sample and pilot (so nobody sees
                                      # sampled comments before labelling);
                                      # prints, writes nothing
  python scripts/gloss.py --try 20 --flagged   # same, likely jokes only
  python scripts/gloss.py --delay 6   # all 900 sampled gaming comments;
                                      # re-runs only fill in missing ones
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from normalize import normalize
from prescreen import load_dotenv, make_client

CLEAN_DIR = Path("data/clean")
SAMPLE_DIR = Path("data/samples")
PRESCREEN_DIR = Path("data/prescreen")
OUT_PATH = Path("data/gloss/glosses.csv")

GAMES = {"leagueoflegends": "League of Legends", "dota2": "Dota 2", "tf2": "Team Fortress 2"}
MODEL = "gemini-3.5-flash"
BATCH = 10
SEED = 419

# A gloss containing any of these may be hinting at humour; listed for review
HUMOUR_RE = r"\b(?:jok\w*|funn\w*|humou?r\w*|meme\w*|sarcas\w*|iron(?:ic\w*|y)|pun|puns|laugh\w*|mock\w*|banter|tease\w*|troll\w*)\b"

PROMPT = """Below are {n} Reddit comments from r/{sub}, a {game} community, \
posted in February 2016. They are lowercased with punctuation removed \
("do nt" means "don't").

For each comment, write a short gloss for a smart adult who has never played \
{game} or read the subreddit. Define only the terms specific to {game} or its \
community that they would not know: names of champions, heroes, classes, \
items, maps or abilities; game mechanics, patches, ranks or MMR; pro players, \
teams, streamers or esports events; community memes, emotes and running bits. \
Write each as "term: neutral definition of a few words", separated by "; ".

Do not define place names, Reddit usernames, keyboard keys, general internet \
slang, or everyday gaming words most adults know (lag, noob, respawn, gg). \
Define each term as it was in early 2016, without mentioning later changes. \
If you are not sure what a term refers to, leave it out rather than guess.

Define each term on its own. Never say what the comment means or what the \
author is doing with a term, never say whether or why it is funny, sarcastic \
or a joke, and never paraphrase it. Describe memes, emotes and running bits \
factually (what they show or where they come from) without words like joke, \
funny, humour, meme, sarcasm or ironic. If a comment has no such terms, write \
NONE.

Reply with only a JSON list of {n} strings, one gloss per comment, in order.

{items}"""


def load_comments(name: str) -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DIR / f"{name}.csv", dtype={"id": str})
    return df[df["kind"] == "comment"][["id", "text"]].assign(community=name)


def ask_glosses(ask, community: str, texts: list, delay: float) -> list:
    items = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    prompt = PROMPT.format(n=len(texts), sub=community, game=GAMES[community], items=items)
    for _ in range(3):
        try:
            reply = ask(prompt)
        except Exception as e:  # rate limit or network hiccup: wait, retry
            print(f"  API error ({e.__class__.__name__}); retrying in 30 s")
            time.sleep(30)
            continue
        finally:
            time.sleep(delay)
        try:
            glosses = json.loads(reply[reply.index("["): reply.rindex("]") + 1])
            if len(glosses) == len(texts) and all(isinstance(g, str) for g in glosses):
                return ["" if g.strip().upper() == "NONE" else g.strip() for g in glosses]
        except ValueError:
            pass
    raise SystemExit(f"{community}: a batch failed 3 times; re-run to continue")


def text_with_gloss(text: str, gloss: str) -> str:
    return f"{text} context {normalize(gloss)}" if gloss else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--try", dest="try_n", type=int, help="trial on N comments outside the sample")
    ap.add_argument("--flagged", action="store_true", help="trial on pre-screen-flagged comments only")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--delay", type=float, default=0, help="seconds between calls (free tier)")
    args = ap.parse_args()
    load_dotenv()
    model = args.model
    ask = make_client("gemini", model)

    used = set(pd.read_csv(SAMPLE_DIR / "sample.csv", dtype={"id": str})["id"])
    pilot = set(pd.read_csv(SAMPLE_DIR / "pilot.csv", dtype={"id": str})["id"])
    pool = pd.concat(load_comments(c) for c in GAMES)

    if args.try_n:
        outside = pool[~pool["id"].isin(used | pilot)]
        if args.flagged:  # likely jokes, where a gloss is most tempted to explain
            flags = pd.concat(pd.read_csv(PRESCREEN_DIR / f"{c}.csv", dtype={"id": str}) for c in GAMES)
            flagged = flags[(flags["llm"] == 1) | (flags["marker"] == 1)]["id"]
            outside = outside[outside["id"].isin(flagged)]
        outside = outside.sample(frac=1, random_state=SEED)
        todo = outside.groupby("community").head(-(-args.try_n // len(GAMES))).head(args.try_n)
    else:
        todo = pool[pool["id"].isin(used)]
        done = pd.read_csv(OUT_PATH, dtype={"id": str}) if OUT_PATH.exists() else pd.DataFrame(columns=["id"])
        todo = todo[~todo["id"].isin(done["id"])]
        print(f"{len(todo)} sampled gaming comments to gloss with {model}")

    for community, group in todo.groupby("community"):
        for start in range(0, len(group), BATCH):
            chunk = group.iloc[start:start + BATCH]
            glosses = ask_glosses(ask, community, chunk["text"].tolist(), args.delay)
            out = chunk.assign(gloss=glosses)
            out["text_gloss"] = [text_with_gloss(t, g) for t, g in zip(out["text"], out["gloss"])]
            out["model"] = model

            if args.try_n:
                for _, r in out.iterrows():
                    print(f"[{community}] {r['text']}\n  gloss: {r['gloss'] or '(none)'}\n")
                continue
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            cols = ["id", "community", "gloss", "text_gloss", "model"]
            done = pd.concat([done, out[cols]], ignore_index=True)
            done.to_csv(OUT_PATH, index=False)  # saved after every batch
            print(f"  {community:<16}{len(done):>4} glossed", end="\r")

    if not args.try_n:
        gloss = done["gloss"].fillna("")
        print(f"\n{len(done)} glosses ({(gloss == '').sum()} with nothing to gloss) -> {OUT_PATH}")
        flagged = done[gloss.str.contains(HUMOUR_RE, case=False)]
        print(f"{len(flagged)} glosses use a humour word; review them before use:")
        for _, r in flagged.iterrows():
            print(f"  {r['id']}  {r['gloss']}")


if __name__ == "__main__":
    main()
