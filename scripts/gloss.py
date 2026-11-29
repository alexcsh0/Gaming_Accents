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
community nicknames wrong and drifted into explaining comments. The prompt
was tightened after a full review of a first run (emotes defined by use,
unverified "voice line" claims, ordinary words treated as terms).

Review step: after generation, clauses ("term: definition") are dropped
when the definition calls something a voice line, catchphrase, quote or
phrase (unverifiable, and a set piece hints at humour), or when listed in
data/gloss/review_drops.csv, the record of a full review of every gloss
against its comment (id, match, reason).

Input:  data/samples/sample.csv + data/clean/<community>.csv
        data/gloss/review_drops.csv
Output: data/gloss/glosses.csv  (id, community, gloss_raw, gloss, text_gloss, model)
        gloss_raw = the model's text; gloss = after the review step;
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
  python scripts/gloss.py --review-only   # re-apply the review step, no API calls
"""

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from normalize import normalize
from prescreen import load_dotenv, make_client

CLEAN_DIR = Path("data/clean")
SAMPLE_DIR = Path("data/samples")
PRESCREEN_DIR = Path("data/prescreen")
OUT_PATH = Path("data/gloss/glosses.csv")
REVIEW_PATH = Path("data/gloss/review_drops.csv")

# Definitions that claim a set phrase; dropped in the review step
PHRASE_CLAIM_RE = r"\b(?:voice lines?|catchphrases?|quotes?|phrases?)\b"

GAMES = {"leagueoflegends": "League of Legends", "dota2": "Dota 2", "tf2": "Team Fortress 2"}
MODEL = "gemini-3.5-flash"
BATCH = 10
SEED = 419

# A gloss containing any of these may be hinting at humour; listed for review
HUMOUR_RE = r"\b(?:jok\w*|funn\w*|humou?r\w*|meme\w*|sarcas\w*|iron(?:ic\w*|y)|pun|puns|laugh\w*|mock\w*|banter|tease\w*|troll\w*|running (?:phrase|reference|gag|bit))\b"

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

Do not gloss ordinary English words, phrases or bare numbers just because \
they could have a game meaning; gloss them only when the comment clearly uses \
the game sense. Only say that a phrase is a voice line, quote or catchphrase \
if you are certain; otherwise leave it out.

Define each term on its own. Never say what the comment means or what the \
author is doing with a term, never say whether or why it is funny, sarcastic \
or a joke, and never paraphrase it. Describe emotes and memes only by what \
they show and where they come from, never by how or why people use them. \
Do not use words like joke, funny, humour, meme, sarcasm, ironic, trolling, \
laughing or "running" (as in running phrase or running reference). If a \
comment has no such terms, write NONE.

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


def review(gloss_raw: str, drops: list) -> str:
    """Drop phrase-claim clauses and clauses matching this id's review drops."""
    kept = []
    for clause in (c.strip() for c in gloss_raw.split(";")):
        definition = clause.split(":", 1)[-1]
        if not clause or re.search(PHRASE_CLAIM_RE, definition, re.I):
            continue
        if any(m.lower() in clause.lower() for m in drops):
            continue
        kept.append(clause)
    return "; ".join(kept)


def finalize(pool: pd.DataFrame) -> pd.DataFrame:
    """Apply the review step to the saved glosses and rebuild text_gloss."""
    df = pd.read_csv(OUT_PATH, dtype={"id": str})
    if "gloss_raw" not in df:  # files written before the review step existed
        df["gloss_raw"] = df["gloss"]
    df["gloss_raw"] = df["gloss_raw"].fillna("")
    drops = pd.read_csv(REVIEW_PATH, dtype={"id": str}).groupby("id")["match"].apply(list)
    df["gloss"] = [review(g, drops.get(i, [])) for i, g in zip(df["id"], df["gloss_raw"])]
    text = df["id"].map(pool.set_index("id")["text"])
    df["text_gloss"] = [text_with_gloss(t, g) for t, g in zip(text, df["gloss"])]
    df = df[["id", "community", "gloss_raw", "gloss", "text_gloss", "model"]]
    df.to_csv(OUT_PATH, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--try", dest="try_n", type=int, help="trial on N comments outside the sample")
    ap.add_argument("--flagged", action="store_true", help="trial on pre-screen-flagged comments only")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--delay", type=float, default=0, help="seconds between calls (free tier)")
    ap.add_argument("--review-only", action="store_true", help="re-apply the review step only")
    args = ap.parse_args()
    load_dotenv()
    model = args.model

    used = set(pd.read_csv(SAMPLE_DIR / "sample.csv", dtype={"id": str})["id"])
    pilot = set(pd.read_csv(SAMPLE_DIR / "pilot.csv", dtype={"id": str})["id"])
    pool = pd.concat(load_comments(c) for c in GAMES)

    if args.review_only:
        todo = pool.iloc[:0]
    elif args.try_n:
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

    ask = make_client("gemini", model) if len(todo) else None
    for community, group in todo.groupby("community"):
        for start in range(0, len(group), BATCH):
            chunk = group.iloc[start:start + BATCH]
            glosses = ask_glosses(ask, community, chunk["text"].tolist(), args.delay)
            out = chunk.assign(gloss_raw=glosses, model=model)

            if args.try_n:
                for _, r in out.iterrows():
                    print(f"[{community}] {r['text']}\n  gloss: {r['gloss_raw'] or '(none)'}\n")
                continue
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            cols = ["id", "community", "gloss_raw", "model"]
            done = pd.concat([done, out[cols]], ignore_index=True)
            done.to_csv(OUT_PATH, index=False)  # saved after every batch
            print(f"  {community:<16}{len(done):>4} glossed", end="\r")

    if not args.try_n:
        done = finalize(pool)
        raw, gloss = done["gloss_raw"], done["gloss"]
        n_raw = raw.str.split(";").map(lambda cs: sum(bool(c.strip()) for c in cs)).sum()
        n_kept = gloss.str.split(";").map(lambda cs: sum(bool(c.strip()) for c in cs)).sum()
        print(f"\n{len(done)} glosses ({(gloss == '').sum()} with nothing to gloss) -> {OUT_PATH}")
        print(f"review step kept {n_kept} of {n_raw} clauses; "
              f"{(raw != gloss).sum()} glosses changed")
        flagged = done[gloss.str.contains(HUMOUR_RE, case=False)]
        print(f"{len(flagged)} glosses use a humour word; review them before use:")
        for _, r in flagged.iterrows():
            print(f"  {r['id']}  {r['gloss']}")


if __name__ == "__main__":
    main()
