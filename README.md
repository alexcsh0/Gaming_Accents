# Gaming Accents

Do humour detectors trained on HaHackathon (SemEval-2021 Task 7) transfer to
gaming subreddits? We test THInC, a fine-tuned RoBERTa and a zero-shot LLM on
hand-labelled comments from r/leagueoflegends, r/DotA2 and r/tf2, with
r/Jokes and r/funny as controls. Report sections are in `report/`, every
results table is in `results/`, and task status is in `TASKS.md`.

## Setup

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

API keys go in `.env` at the repo root: `GEMINI_API_KEY` (pre-screen,
glosses) and `ANTHROPIC_API_KEY` (zero-shot detector). They are only needed
to regenerate API outputs; those outputs are committed and cached.

## Raw data (not in git)

| File(s) | Source | Put in |
|---|---|---|
| `gaming_leagueoflegends.csv`, `gaming_dota2.csv`, `gaming_tf2.csv`, `humor_jokes.csv`, `humor_funny.csv` | [linanqiu/reddit-dataset](https://github.com/linanqiu/reddit-dataset) | `data/raw/reddit/` |
| `train.csv`, `dev.csv`, `gold-test-27446.csv` | HaHackathon, from the THInC paper's Zenodo record | `data/raw/SemEval-2021/` |
| `conceptnet-assertions-5.7.0.csv.gz` (THInC only) | ConceptNet 5.7 | `data/raw/` |

## Run order

Run everything from the repo root. Each script's docstring explains its
options.

| Step | Command | Writes |
|---|---|---|
| 1 | `python scripts/clean.py` | `data/clean/` |
| 2 | `python scripts/normalize.py` | `data/clean/hahackathon_*.csv` |
| 3 | `python scripts/prescreen.py --provider gemini --model gemini-3.5-flash-lite` | `data/prescreen/` |
| 4 | `python scripts/sample.py --annotators Alex Brendon Parmveer` | `data/samples/sample.csv`, `labels/sheet_*.csv` |
| 5 | `python scripts/pilot.py --annotators Alex Brendon Parmveer` | `data/samples/pilot.csv`, `labels/pilot_*.csv` |
| 6 | Label the sheets, then `python scripts/agreement.py pilot` or `main` | `results/agreement_main.*` |
| 7 | `python scripts/finalize.py` | `data/final/testset.csv` |
| 8 | `python scripts/roberta.py` | `predictions/roberta.csv` |
| 9 | `python scripts/gloss.py` | `data/gloss/glosses.csv` |
| 10 | `python scripts/zeroshot.py` | `predictions/llm.csv` |
| 11 | `python scripts/thinc_train.py series`, then `train --variant normalized`; `python scripts/thinc_predict.py`; `python scripts/thinc_feature_shift.py` | `predictions/thinc*.csv`, `results/thinc_*` |
| 12 | `python scripts/evaluate.py` | `results/` (main tables) |
| 13 | `python scripts/accent.py` | `results/` (baseline and accent tables) |
| 14 | `python scripts/extra_tables.py` | `results/` (pilot agreement, cleaning counts, THInC in-domain and shift tables) |

Steps 4 and 5 rebuild the labelling sheets with empty labels, so don't rerun
them once labelling has started. The outputs of steps 1–11 are committed, so
steps 12–14 rebuild every results table from the repo alone in seconds.
