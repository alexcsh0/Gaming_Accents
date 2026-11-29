"""Zero-shot humour detection with Claude: no training, one question per text.

Asks the labelling guide's Q1 for every text: is the author trying to be
funny? Only the text is sent (no community name), as for the other
detectors. Runs through the Message Batches API (half price) and never
falls back to another model; refusals are kept as their own outcome.

Inputs:
  data/clean/hahackathon_test.csv
  data/samples/sample.csv + data/clean/<community>.csv
  data/gloss/glosses.csv        optional; adds condition=gloss rows

Outputs:
  predictions/llm_raw.csv     one row per item sent: answer, stop reason,
                              tokens, batch id. This is the cache: re-runs
                              only send items without a final answer
  predictions/llm.csv         testset, id, condition, score, pred, refused
                              (score = pred = the 0/1 answer; refused
                              rows get pred 0)
  predictions/llm_meta.json   model, prompt, settings, counts, tokens, F1

Usage (repo root, .venv active, ANTHROPIC_API_KEY in .env):
  python scripts/zeroshot.py --try 20         # 20 HaHackathon dev items, live
                                              # calls, prints F1; writes nothing
  python scripts/zeroshot.py                  # batch everything unanswered,
                                              # wait, write outputs
  python scripts/zeroshot.py --collect <id>   # pick up an earlier batch
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import anthropic
import pandas as pd
from sklearn.metrics import f1_score

from prescreen import load_dotenv

CLEAN_DIR = Path("data/clean")
SAMPLE_PATH = Path("data/samples/sample.csv")
GLOSS_PATH = Path("data/gloss/glosses.csv")
PRED_DIR = Path("predictions")
RAW_PATH = PRED_DIR / "llm_raw.csv"

MODEL = "claude-sonnet-5-5"
EFFORT = "low"          # classification needs little reasoning
MAX_TOKENS = 2048       # thinking counts toward this, so leave headroom
ROUNDS = 3              # resubmit errored, expired or cut-off items up to this often
FINAL = {"end_turn", "refusal"}

# Q1 of the labelling guide, so the detector answers the annotators' question
SYSTEM = """You will be shown a short text from social media inside <text> tags. \
It has been lowercased and its punctuation removed (for example "do nt" means \
"don't" and "i m" means "I'm").

Decide whether the author is trying to be funny. Judge the author's intent, not \
whether the text is actually funny: a bad pun is still an attempt at humour, and \
a funny event described in a straight way is not.

Counts as trying to be funny: jokes, puns, wordplay, one-liners; sarcasm and \
irony; deliberate exaggeration or absurdity; teasing, banter and playful trash \
talk; memes, copypasta and running bits used as a joke; a joke in part of the \
text, even if the rest is serious.

Does not count: sincere questions, advice, complaints, news; reactions that only \
laugh at something else ("lol same", "haha"); plain hostility or insults with no \
playful framing; quoting or describing something funny without adding a joke.

Answer with funny = true if the author is trying to be funny, otherwise false."""

SCHEMA = {
    "type": "object",
    "properties": {"funny": {"type": "boolean"}},
    "required": ["funny"],
    "additionalProperties": False,
}


def params(text: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": f"<text>\n{text}\n</text>"}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def read_answer(msg) -> dict:
    row = {"answer": None, "stop_reason": msg.stop_reason,
           "input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    if msg.stop_reason == "end_turn":
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            row["answer"] = int(json.loads(text)["funny"])
        except (ValueError, KeyError, TypeError):
            row["stop_reason"] = "unparsed"
    return row


def load_items() -> pd.DataFrame:
    """Every text to score: testset, id, condition, text, custom_id."""
    test = pd.read_csv(CLEAN_DIR / "hahackathon_test.csv")
    parts = [pd.DataFrame({"testset": "hahackathon", "id": test["id"].astype(str),
                           "condition": "plain", "text": test["text"].fillna("")})]

    key = pd.read_csv(SAMPLE_PATH, dtype={"id": str})[["id", "community"]]
    texts = pd.concat(pd.read_csv(CLEAN_DIR / f"{c}.csv", dtype={"id": str})[["id", "text"]]
                      for c in key["community"].unique())
    sample = key.merge(texts, on="id", how="left", validate="one_to_one")
    if sample["text"].isna().any():
        raise SystemExit("some sampled ids have no text in data/clean/")
    parts.append(sample.rename(columns={"community": "testset"}).assign(condition="plain"))

    if GLOSS_PATH.exists():
        g = pd.read_csv(GLOSS_PATH, dtype={"id": str})
        parts.append(pd.DataFrame({"testset": g["community"], "id": g["id"],
                                   "condition": "gloss", "text": g["text_gloss"]}))

    items = pd.concat(parts, ignore_index=True)[["testset", "id", "condition", "text"]]
    items["custom_id"] = items["testset"] + "-" + items["condition"] + "-" + items["id"]
    return items


def collect(client, batch_id: str) -> pd.DataFrame:
    while (batch := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        c = batch.request_counts
        print(f"  {batch_id}: {c.processing} processing, {c.succeeded} done", end="\r")
        time.sleep(30)
    print()
    rows = []
    for r in client.messages.batches.results(batch_id):
        if r.result.type == "succeeded":
            row = read_answer(r.result.message)
        else:  # errored, canceled or expired: retried next round
            row = {"answer": None, "stop_reason": r.result.type, "input_tokens": 0, "output_tokens": 0}
        rows.append({"custom_id": r.custom_id, **row, "batch_id": batch_id})
    return pd.DataFrame(rows)


def try_on_dev(client, n: int):
    dev = pd.read_csv(CLEAN_DIR / "hahackathon_dev.csv").sample(n, random_state=419)
    rows = []
    for _, r in dev.iterrows():
        row = read_answer(client.messages.create(**params(r["text"])))
        rows.append(row)
        print(f"  gold {r['is_humor']}  answer {row['answer']}  {row['stop_reason']:<9} {r['text'][:70]}")
    out = pd.DataFrame(rows)
    ok = out["answer"].notna()
    print(f"\nF1 on {ok.sum()} answered dev items: "
          f"{f1_score(dev['is_humor'][ok.values], out['answer'][ok].astype(int)):.3f}")
    print(f"stop reasons: {out['stop_reason'].value_counts().to_dict()}")
    print(f"tokens: {out['input_tokens'].sum()} in, {out['output_tokens'].sum()} out "
          f"(mean {out['output_tokens'].mean():.0f} out per item)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--try", dest="try_n", type=int, help="live test on N HaHackathon dev items")
    ap.add_argument("--collect", help="batch id submitted earlier")
    args = ap.parse_args()
    load_dotenv()
    client = anthropic.Anthropic()

    if args.try_n:
        try_on_dev(client, args.try_n)
        return

    items = load_items()
    raw = (pd.read_csv(RAW_PATH, dtype={"custom_id": str, "batch_id": str})
           if RAW_PATH.exists() else pd.DataFrame(columns=["custom_id", "stop_reason"]))

    def save(new):
        nonlocal raw
        raw = pd.concat([raw, new], ignore_index=True).drop_duplicates("custom_id", keep="last")
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(RAW_PATH, index=False)

    if args.collect:
        save(collect(client, args.collect))

    for _ in range(ROUNDS):
        done = set(raw.loc[raw["stop_reason"].isin(FINAL), "custom_id"])
        todo = items[~items["custom_id"].isin(done)]
        if todo.empty:
            break
        batch = client.messages.batches.create(requests=[
            {"custom_id": r.custom_id, "params": params(r.text)} for r in todo.itertuples()])
        print(f"submitted batch {batch.id} ({len(todo)} requests); "
              f"if interrupted: python scripts/zeroshot.py --collect {batch.id}")
        save(collect(client, batch.id))

    out = items.merge(raw, on="custom_id", how="left")
    final = out["stop_reason"].isin(FINAL)
    if not final.all():
        print(f"WARNING: {(~final).sum()} items still have no final answer after {ROUNDS} rounds")
    out = out[final].copy()
    out["refused"] = (out["stop_reason"] == "refusal").astype(int)
    out["pred"] = out["answer"].fillna(0).astype(int)
    out["score"] = out["pred"]
    out[["testset", "id", "condition", "score", "pred", "refused"]].to_csv(
        PRED_DIR / "llm.csv", index=False)

    gold = pd.read_csv(CLEAN_DIR / "hahackathon_test.csv", dtype={"id": str})
    haha = out[(out["testset"] == "hahackathon")].merge(gold[["id", "is_humor"]], on="id")
    meta = {
        "model": MODEL,
        "effort": EFFORT,
        "thinking": "adaptive (model default)",
        "max_tokens": MAX_TOKENS,
        "fallback_model": None,
        "system_prompt": SYSTEM,
        "output_schema": SCHEMA,
        "rows": {f"{t}/{c}": int(n) for (t, c), n in out.groupby(["testset", "condition"]).size().items()},
        "stop_reasons": out["stop_reason"].value_counts().to_dict(),
        "refused_by_testset": out.groupby("testset")["refused"].sum().astype(int).to_dict(),
        "missing": int((~final).sum()),
        "tokens": {"input": int(raw["input_tokens"].sum()), "output": int(raw["output_tokens"].sum())},
        "hahackathon_test_f1": round(f1_score(haha["is_humor"], haha["pred"]), 4),
        "batch_ids": sorted(raw["batch_id"].dropna().unique().tolist()),
        "predicted_on": date.today().isoformat(),
        "sdk_version": anthropic.__version__,
    }
    (PRED_DIR / "llm_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"HaHackathon test F1 {meta['hahackathon_test_f1']}  (refusals counted as 0)")
    print(f"stop reasons {meta['stop_reasons']}")
    print(f"{len(out)} predictions -> {PRED_DIR / 'llm.csv'}")


if __name__ == "__main__":
    main()
