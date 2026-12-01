# Gaming Accents: Task List

Status as of 2026-11-30. Source documents: the project proposal and the labelling guide (PDFs, not in git).

This is the single place that says what is left, who owns it, and what "done" means. Tick a box only when every "done when" line under it is true.

---

## 1. Where we are

**Done (Brendon, Nov 25):** Reddit data cleaned (`scripts/clean.py`) · HaHackathon put in the same stripped format (`scripts/normalize.py`) · LLM pre-screen (`scripts/prescreen.py`) · frozen sample of 1,496 items (`scripts/sample.py`, `data/samples/sample.csv`) · pilot and main labelling sheets (`labels/`) · agreement script (`scripts/agreement.py`) · labelling guide draft.

**Done (all three, by Nov 30):** pilot labelled (κ on funny 0.69) · all three main sheets labelled, no blanks · RoBERTa and zero-shot LLM predictions, plain and gloss (Track C) · glosses for all 900 gaming comments (C3) · THInC go/no-go passed (B1) · THInC retrained and predictions generated (B2–B4) · per-theory F1 and feature/contribution-shift artifacts generated (B5 analysis, report write-up pending).

**Done (Brendon, Nov 30):** gold test set frozen (`data/final/testset.csv`, 1,496 items, 0 skipped) · main-round agreement report (`results/agreement_main.md`) · evaluation script and every results table, including THInC (`scripts/evaluate.py`, `results/`) · re-pilot command · data-section draft (`report/data_section.md`).

**Done (Alex, Nov 30):** accent-analysis tables (`scripts/accent.py`: `results/human_f1.md`, `results/gloss_effects.md`, `results/error_pool.csv`) · baselines and accent-analysis drafts (`report/baselines.md`, `report/accent_analysis.md`).

**Checked (Dec 1):** every script compiles; `evaluate.py --self-test` passes; rerunning `evaluate.py`, `agreement.py pilot` and `main`, `finalize.py --check`, `accent.py`, `gloss.py --review-only`, `roberta.py` (saved model) and `zeroshot.py` (from its cache, no API calls) reproduces every committed file exactly. Not rerun here: `clean.py` and `normalize.py` (need `data/raw/`) and the THInC scripts (need the trained model in `models/`, which only Parmveer has).

**Waiting on:** THInC per-theory write-up (B5) · review of the C4 and C5 drafts · shared report sections (R1) · presentation (R2) · README (H1).

**Main-round agreement on `funny` is low:** Fleiss' κ 0.35 overall, below 0.6 in every community (r/DotA2 0.11). Decision: option (a), see A4.

**Do we still have to label by hand? Yes.** The hand-labelled test set is objective 1 and the ground truth for everything else. The LLM pre-screen flags only decided which comments got sampled. They must never become labels: that would be circular, and the zero-shot LLM is one of the detectors being tested.

---

## The pilot (done)

All three labelled the 50 pilot items alone and committed their sheets. Pairwise κ on `funny`: 0.92, 0.54 and 0.61 (Fleiss' 0.69); on `ingroup`: 0.64, 0.76 and 0.80 (Fleiss' 0.73). That passed the 0.6 threshold, so the main round went ahead without a re-pilot. κ is recorded in the guide; a short meeting agreed the pilot was fine and added no rules (A2).

---

## 2. How the work is split

There are three tracks plus shared labelling. Each track owner also writes their own section of the report.

| Track | Owner | Owns | Needs from others |
|---|---|---|---|
| **A. Data & evaluation** | Brendon | Pilot, agreement, adjudication, frozen gold test set, evaluation script that builds every results table | Nothing to start. Prediction files to fill the tables. |
| **B. THInC & theories** | Alex *or* Parmveer | THInC go/no-go, THInC predictions, per-theory analysis | Glosses from C (only for task B4) |
| **C. Baselines & accent test** | the other one | RoBERTa, zero-shot LLM, jargon glosses, in-group and gloss analysis, error examples | Nothing to start |
| **Labelling** | All three | ~665 rows each | Pilot meeting first |

**Why the split is parallel:** detectors only need comment *text*, not labels. Tracks B and C run predictions on all 1,496 sampled items (plus HaHackathon test) right away. Track A writes the evaluation script against the file formats in §3, using dummy data until the real labels and predictions arrive. Two joins are unavoidable:

1. **Gold labels (A5) → final numbers.** Evaluation needs the test set. Everyone labels in parallel with their track work, so this join is about labelling hours, not about waiting on another person's code.
2. **Glosses (C3) → THInC glossed run (B4).** C3 is quick and needs no labels, so C should do it first.

If THInC fails its go/no-go (B1), the proposal's fallback applies: drop per-theory analysis. Track B then takes over C4 (error examples) and the gloss leak check in C3, and co-writes the accent-analysis section.

**Suggested order for each person:**
- **Brendon:** A1 → pilot labelling → A2 → A3 (evaluation script on dummy data) → main labelling → A4 → A5 → A6
- **Track B:** pilot labelling → B1 → main labelling in sittings between B2 runs → B3 → B4 → B5
- **Track C:** pilot labelling → C3 (glosses) → C1, C2 → main labelling in sittings between runs → C4 → C5

Labelling is the critical path. Start your main sheet as soon as the guide is final, and slot sittings in while models train or API calls run.

---

## 3. Shared file formats (the contract between tracks)

Agree on these once and don't change them without telling everyone. With these fixed, no track has to read another track's code.

**Test sets.** There are six:
- `hahackathon`: from `data/clean/hahackathon_test.csv`, gold column `is_humor`
- `jokes`, `funny`, `leagueoflegends`, `dota2`, `tf2`: from `data/final/testset.csv`

**Gold test set: `data/final/testset.csv`** (one row per item; written by A5)
`id, community, half, text, funny, ingroup, unsure, n_labels`
- `half`: `random`, `prescreened` or `census`, copied from `data/samples/sample.csv`
- `unsure`: 1 if any annotator ticked it
- `n_labels`: 3 for the shared items (majority of three), 1 for the rest

**Predictions: `predictions/<detector>.csv`** (`detector` is `thinc`, `roberta` or `llm`)
`testset, id, condition, score, pred`
- `condition`: `plain`, or `gloss` (C3 text with the gloss added)
- `score`: probability or confidence in [0, 1]; `pred`: 0/1
- Cover **every** sampled id (all 1,496) plus all 1,000 HaHackathon test ids. The evaluation script filters to labelled items, so predictions never wait for labels.

**THInC per-theory scores: `predictions/thinc_theories.csv`**
`testset, id, condition, incongruity, surprise, superiority, relief` (each is that theory classifier's score)

**Glosses: `data/gloss/glosses.csv`** (written by C3)
`id, community, gloss, text_gloss, model`
- `text_gloss` is the comment with the gloss added, passed through `normalize()`. It is the exact input for the `gloss` condition.

**Results:** `results/*.csv`, plus a `.md` copy of each table, ready to paste into the report.

---

## 4. Decisions to make first (one short meeting)

Each item has a recommendation so the meeting can just confirm it. Record the outcomes here.

- [x] **D1. Is r/funny a sixth test set?** It is not in the proposal, but `sample.py` already includes it. *Recommend: keep it.* Two non-gaming Reddit sets separate "Reddit style" from "gaming accent". Report it as a deviation from the proposal.
  - ✅ Kept. Every results table includes it, and the data section lists it as a deviation.
- [x] **D2. Which items count for the headline F1?** Half of each gaming and r/funny sample was picked by the pre-screen, which raises the share of humour, and F1 depends on that share. *Recommend: headline numbers on the full set; a robustness row on the `random` half only; and the humour base rate reported next to every F1.*
  - ✅ Confirmed and implemented. `evaluate.py` produces `results/gap.md` (full set) and `results/gap_random.md` (random half), both with the base rate and all-joke F1. The data-section draft uses the full sets as headline values.
- [x] **D3. How are main-round disagreements resolved?** *Recommend: compute κ on the raw pairs first. Then the third person (the one not in that pair) decides each disagreement without seeing who said what.* Dropping disagreements would leave only the easy items. An item is dropped if either annotator marked it `skip`.
  - Group decision, to cut the work to ~665 rows each: 50 items per community (25 random + 25 pre-screened; 50 for r/Jokes) are labelled by all three, and the majority decides. κ comes from these 250. Every other item has one label. An item is dropped if anyone marked it `skip`. Optional before the paper (Dec 10): add second labels to the single-label items. Report the single labels as a limitation.
- [x] **D4. Which LLMs?** The zero-shot detector must **not** be a Gemini model, because Gemini helped choose the sample. *Recommend: one non-Gemini model for the zero-shot detector, and a different model for writing glosses (so the detector isn't helped by its own explanations).* Record exact model IDs and settings.
  - Settled by Track C: Claude Sonnet (`claude-sonnet-5-5`) is the zero-shot detector, and Gemini (`gemini-3.5-flash`) writes the glosses. Current Claude models don't accept a temperature setting, so the meta file records the effort level instead.
- [x] **D5. How are decision thresholds set?** *Recommend: 0.5, or tuned on HaHackathon **dev** only. Never tune on any community set.*
  - ✅ Track B and C both use a fixed 0.5 (see C1).
- [x] **D6. Track owners.** Alex and Parmveer pick Track B or C.
  - Alex has Track C, Parmveer has Track B.
- [x] **D7. THInC stays in (B1, Nov 30):** the full pipeline ran on 20 new gaming comments with no failures. The Llama-2 feature group was skipped as specified in the proposal.

---

## 5. Track A: Data & evaluation (Brendon)

- [x] **A1. Finish the pilot setup**
  - **Status (Nov 30):** done. Re-pilot command: `python scripts/pilot.py --repilot --annotators Alex Brendon Parmveer` writes 30 new items (never from the main sample, the pilot or an earlier re-pilot) to `data/samples/repilot.csv` and `labels/repilot_<name>.csv`; `python scripts/agreement.py repilot` scores it. Tested with `--out-dir` into a throwaway folder (output discarded). r/tf2 has no flagged comments left, so its re-pilot items are all random. The original pilot still reproduces exactly from its seed. Not needed so far: pilot κ on funny was 0.69.
  - Make sure everyone has the pilot sheets and the guide.
  - Add a script option that builds a 30-item re-pilot: new items only, excluding the main sample and the current pilot. This is in case κ < 0.6.
  - **Done when:** the three pilot sheets are with annotators, and the re-pilot command exists and has been tested (its output can be thrown away).

- [x] **A2. Pilot agreement and meeting**
  - **Status (Nov 30):** pilot κ: funny 0.92 / 0.54 / 0.61 pairwise (Fleiss 0.69), ingroup 0.64 / 0.76 / 0.80 (Fleiss 0.73). Main labelling has started and finished. Done: κ is recorded in the guide. A short pilot meeting agreed the pilot was fine and added no rules; the guide notes this, and the main round used it as drafted.
  - Run `python scripts/agreement.py pilot`, then go through every disagreement together.
  - **Done when:**
    - Pairwise κ for `funny` and `ingroup` is recorded in the guide.
    - Every disagreement has an agreed label.
    - Each new rule is added to "Rules added after the pilot" (case, decision, example).
    - If `funny` κ is below 0.6: tighten the rules, run a 30-item re-pilot, and repeat until it reaches 0.6.
    - The final guide (v1) is shared and main labelling has started.
  - Note: the pilot's r/Jokes items are post titles, often with no punchline. Don't write r/Jokes rules from those items alone.

- [x] **A3. Evaluation script** (write it on dummy files in the §3 formats; no need to wait for anything)
  - **Status (Nov 30):** done, and rerun on the real test set after THInC outputs existed. `python scripts/evaluate.py` now writes the gap, gap_random, gap_no_unsure, gap_unanimous, ingroup, gloss and theories tables (.csv + .md) to `results/`, including THInC in all applicable tables. `python scripts/evaluate.py --self-test` builds dummy files in the §3 formats and asserts that a perfect predictor gets F1 = 1 (CI [1, 1]), a constant-0 predictor gets 0, F1 matches scikit-learn, and a missing labelled id fails. It also reports HaHackathon on its 6–35-word subset and a pooled gaming row. The real run used 10,000 resamples.
  - Input: the gold test set, `data/clean/hahackathon_test.csv` and `predictions/*.csv`.
  - Output:
    - **Gap table:** F1 for the humorous class, with a 95% bootstrap CI (≥ 10,000 resamples, items resampled within each test set), for 3 detectors × 6 test sets. Also n, humour base rate, and the gap from HaHackathon with its own CI.
    - **Robustness tables:** `random` half only (D2), and with `unsure` items excluded.
    - **In-group split:** F1 for `ingroup = 1` vs `ingroup = 0`, by detector and gaming community, with n per cell. Flag any cell with fewer than 20 humorous items.
    - **Gloss table:** F1 on in-group items, `plain` vs `gloss`, using a *paired* bootstrap (same items resampled together) for the difference. Plus the same comparison on non-in-group items as a placebo control.
    - **Per-theory table:** F1 of each THInC theory classifier on each test set, with CIs, from `thinc_theories.csv`.
  - **Done when:**
    - One command writes every table to `results/`.
    - It runs on the dummy data, and a hand-checked case (a perfect predictor gets F1 = 1, a constant-0 predictor gets F1 = 0) passes as an assert.
    - It fails loudly if any prediction file is missing a labelled id.

- [x] **A4. Main-round agreement report**
  - **Status (Nov 30):** done. `python scripts/agreement.py main` runs with no warnings and writes `results/agreement_main.csv` / `.md`. Fleiss' κ on `funny` (250 shared items): LoL 0.51, r/funny 0.38, r/Jokes 0.33, TF2 0.29, Dota 2 0.11; all 0.35. On `ingroup`: 0.67 overall. **Every community misses κ ≥ 0.6.** Every community meets ≥ 60 humorous items (93–175). 0 skipped; 0.4% of items marked unsure.
  - ✅ **Decision (Nov 30): option (a).** Report low κ as a limitation, and add a robustness table on the shared items all three agreed on (`results/gap_unanimous.md`, written by `evaluate.py`). It is small (131 items, 46 humorous; Dota 2 has 2), so read the pooled gaming row (79 items, 19 humorous). A qualitative look at the disagreements may follow after the presentation.
  - **Done when:** `python scripts/agreement.py main` runs with no warnings (no blank or invalid cells), and a table in `results/` gives, per community, κ for `funny` and `ingroup`, the number of items, the number skipped, the share marked unsure, and the number of agreed-humorous items. Each community is checked against the proposal targets (κ ≥ 0.6; ≥ 60 humorous items), and any community that misses is named, with what we do about it.

- [x] **A5. Adjudicate and freeze the gold test set**
  - **Status (Nov 30):** done. `python scripts/finalize.py` wrote `data/final/testset.csv`: 1,496 items, 0 skipped, 650 humorous. Per community (items / humorous / in-group): LoL 300 / 109 / 214, Dota 2 300 / 116 / 211, TF2 300 / 93 / 181, r/Jokes 296 / 157 / 17, r/funny 300 / 175 / 15. **Frozen as of Nov 30.** From now on it changes only with a note here saying why.
  - **Done when:**
    - Shared items take the majority of three; all other items take their one label (D3).
    - `data/final/testset.csv` exists in the §3 format: one row per non-skipped item, no blank labels, ids matching `sample.csv`.
    - It is committed and announced as frozen. After this, it changes only with a note here saying why.

- [x] **A6. Write-up: Data section**
  - **Status (Nov 30):** done: `report/data_section.md`, checked against the data, with every number filled in. Cleaning-stage counts are in `data/clean/cleaning_counts.csv` (`python scripts/clean.py --counts-only`).
  - **Done when:** the report has the sources, the cleaning steps with row counts at each stage, the sampling design (random vs pre-screened halves, census for r/Jokes), the annotation procedure, κ, the adjudication method, the final counts per community, and the ethics handling (usernames dropped, skip rule).

---

## 6. Track B: THInC & humour theories

- [x] **B1. THInC go/no-go** (do this first; it is the biggest technical risk)
  - **Status (Nov 30):** passed. The smoke/feature run processed 20 gaming comments (7 League of Legends, 7 Dota 2, 6 TF2) outside the frozen/pilot samples. The 164-column Llama-free feature layout produced finite features for every item with no exceptions or unexpected NaNs (`results/thinc_b1_report.json`). The supporting 20-item series and feature artifacts are `predictions/thinc_b1_series.json` and `predictions/thinc_b1_features.csv`.
  - Run THInC's feature step on **new text**: 20 gaming comments from `data/clean/`, skipping the Llama-2 feature group as the proposal says.
  - **Done when:** either (a) features come out for all 20 with no manual fixes, and the decision "THInC stays in" is written in §4, or (b) the failure is documented in one paragraph (what breaks and why it can't be fixed in reasonable time) and the fallback is announced to the group.

- [x] **B2. Retrain THInC on normalized text**
  - **Status (Nov 30):** done. The normalized THInC model reached HaHackathon test F1 **0.8449** at threshold 0.5 (`results/thinc_b2_normalized.json`); the original-format reference reached **0.8476** (`results/thinc_b2_original.json`). The paper reference is 0.8508. The trained normalized bundle is `models/thinc_normalized.pkl.gz`.
  - All test text is lowercased with punctuation stripped. If THInC is trained on original-format text, part of any gap is just formatting.
  - Compute features on `data/clean/hahackathon_train.csv` (normalized `text` column) and retrain the four theory classifiers and the ensemble.
  - **Done when:**
    - In-domain ensemble F1 on normalized HaHackathon **test** is reported. For reference, also report the original-format model, to measure the format cost.
    - The decision threshold follows D5.
    - Anything that differs from the paper's setup is listed.

- [x] **B3. THInC predictions**
  - **Status (Nov 30):** done. `predictions/thinc.csv` and `predictions/thinc_theories.csv` each contain **3,396** rows covering 1,000 HaHackathon IDs, 1,496 Reddit plain IDs, and 900 gaming gloss IDs. There are no missing rows or NaN scores.
  - **Done when:** `predictions/thinc.csv` and `predictions/thinc_theories.csv` cover all 1,496 sample ids plus the 1,000 HaHackathon test ids for the `plain` condition, in the §3 formats, with no missing rows.

- [x] **B4. THInC on glossed text** (needs `data/gloss/glosses.csv` from C3)
  - **Status (Nov 30):** done. Both THInC prediction files include gloss rows for all 900 gaming items.
  - **Done when:** `gloss` rows for every gaming item in C3's file are added to both prediction files.

- [ ] **B5. Per-theory analysis**
  - **Status (Nov 30):** analysis artifacts are complete: `scripts/evaluate.py` generated `results/theories.csv`; `scripts/thinc_feature_shift.py` generated `results/thinc_feature_shift.csv`, `results/thinc_feature_shift_summary.json`, `results/thinc_feature_shift.png`, `results/thinc_theory_score_shift.csv`, and `results/thinc_contribution_shift.png`. The missing part is the short reading, hypothesis verdict, and per-theory report section.
  - **Done when:**
    - The per-theory F1 table (from A3) has a short reading.
    - There is a feature-shift comparison: for each theory's most important features, how their values or contributions on each gaming set differ from HaHackathon (e.g. standardized mean difference), shown in at least one figure.
    - There is a one-paragraph verdict on the proposal's hypothesis (superiority holds; incongruity and surprise fail): supported, partly supported, or not supported, citing the numbers.
    - This is written up as the per-theory section of the report.

---

## 7. Track C: Baselines & accent test

- [x] **C1. RoBERTa baseline**
  - **Status (Nov 28):** done (`scripts/roberta.py`, `predictions/roberta.csv`, `predictions/roberta_meta.json`).
    - Trained on normalized HaHackathon. Best dev epoch: 1 of 4. Training took 8 min on the Mac's GPU, seed 419; all settings are in the meta file.
    - HaHackathon test F1 **0.9366** at threshold 0.5.
    - `plain` predictions for all 1,000 HaHackathon + 1,496 sample ids.
    - D5: uses a fixed 0.5 threshold. Tuning on dev picked 0.2, which gained +0.002 dev F1 and lost test F1. The tuned value is recorded in the meta file.
    - Compared with the THInC paper's RoBERTa benchmark: **0.943** (Table 1: humorous-class F1 on the HaHackathon test set, `roberta-large`, 10 epochs, text format not stated). Ours is 0.9366 with `roberta-base` on stripped text, 0.006 lower, which is consistent with the smaller model and the missing punctuation. The THInC ensemble itself scores 0.851. Source: arXiv 2409.01232.
    - `gloss` predictions for all 900 glossed gaming comments; `predictions/roberta.csv` now has 3,396 rows.
  - Fine-tune `roberta-base` on normalized HaHackathon train; choose epochs and threshold on dev (D5).
  - **Done when:**
    - In-domain F1 on normalized HaHackathon test is reported; it should be in the range the THInC paper reports for its RoBERTa benchmark, and any difference is explained.
    - `predictions/roberta.csv` covers all `plain` ids (§3) and later all `gloss` ids.
    - Seed, hyperparameters and training time are recorded.

- [x] **C2. Zero-shot LLM detector**
  - **Status (Nov 28):** done (`scripts/zeroshot.py`, `predictions/llm.csv`, `llm_raw.csv`, `llm_meta.json`).
    - Model `claude-sonnet-5-5` at effort `low`, run through the Batch API with no fallback model. Temperature can't be set on current Claude models, so all raw answers are saved instead.
    - Prompt is in the script word for word (guide Q1); text only, no community name.
    - HaHackathon test F1 **0.9607**.
    - `plain` predictions for all 2,496 ids: 0 refusals, 0 missing, 0 retries. Cost about $1.50; the batch id is in the meta file.
    - `gloss` predictions for all 900 glossed gaming comments (0 refusals, 0 missing); `predictions/llm.csv` now has 3,396 rows. Total Claude cost about $2.06 over two batches.
    - D4 in practice: Claude is the detector, and the glosses come from Gemini (see C3).
  - The prompt uses the labelling guide's Q1 definition: the author's *intent* to be funny, not whether it is funny.
  - The model sees only the text (no community name), like the other detectors, using the model chosen in D4.
  - **Done when:**
    - The prompt is committed word for word.
    - `predictions/llm.csv` covers every `plain` id (and later every `gloss` id), with no missing or unparsed answers (retry until there are none, and report how many retries).
    - The model ID and run date are recorded.

- [x] **C3. Jargon glosses** (do this first; it needs no labels, and B4 waits on it)
  - **Status (Nov 29):** done. `data/gloss/glosses.csv` has all **900** glosses.
    - Model `gemini-3.5-flash`: Gemini, so not the detector's model. In trials, Flash-Lite (the pre-screen model) got community nicknames wrong and started explaining comments.
    - The prompt went through 3 trial rounds on gaming comments *outside* the sample, including likely jokes. Final rules: game and community terms only (no places, usernames or general slang); leave out unsure terms; use the early-2016 meaning; no humour words; never explain the comment.
    - Gloss placement: `text_gloss` = comment + " context " + normalized gloss, or the comment alone when there's nothing to gloss.
    - The full run scans every gloss for humour words (joke, funny, meme, sarcasm, mock…) and lists any matches for review.
    - A full review of the first run (every gloss read against its comment) led to a tighter prompt, and all 900 were regenerated.
    - A second full review flagged 15 clauses (1 leak, 10 interpretations, 4 likely wrong facts) plus unverifiable "voice line / catchphrase" claims. A review step in `scripts/gloss.py` now drops those, recorded in `data/gloss/review_drops.csv`. It kept 1,100 of 1,129 clauses, and 299 of 900 glosses are empty.
    - Final checks: 0 flagged clauses left, 0 phrase claims, and the only humour-word hit is "troll" in "trundle: playable troll champion" (the champion's race). Gemini's original text is kept in `gloss_raw`.
    - C1 and C2 gloss predictions done.
    - Spot-check: Alex checked 30 League glosses after finishing his main sheet: 0 leaks, 0 wrong facts. The group agreed to skip a second-person check; Dota 2 and TF2 accuracy rests on the two full reviews above. Known weak spot: a few person-identity claims (nicknames, coaches, players) that couldn't be verified.
  - Generate a gloss for **every** gaming item (900), not just in-group ones. Only the in-group ones are tested, but having them all removes the wait for labels and gives the placebo control.
  - The gloss is one line defining game or community terms only. If the comment has no jargon, the gloss is empty. Use the gloss model from D4.
  - Glosses must **not** explain the joke, say whether the comment is funny, or paraphrase it.
  - Decide where the gloss goes (e.g. appended after the comment) and apply it the same way everywhere, then run the result through `normalize()`.
  - **Done when:**
    - `data/gloss/glosses.csv` exists in the §3 format and the gloss prompt is committed.
    - A second person (Track B, or A if B is busy) has spot-checked 30 random glosses for leaks, and the leak count is reported. More than 2 leaks means fixing the prompt and regenerating.
    - The file is announced to Track B.

- [x] **C4. Accent analysis: in-group split and gloss result**
  - **Status (Dec 1):** done: `report/accent_analysis.md`. `scripts/accent.py` writes the extra tables it cites: in-group rates and differences by half (`results/ingroup_rates.md`, `ingroup_diffs.md`), gloss difference-in-differences and changed predictions vs random (`gloss_did.md`, `gloss_flips.md`), gloss effects, human agreement (`human_f1.md`, `human_compare.md`) and the error pool. Revised after an adversarial review: MCC next to F1, a split by random vs pre-screened half, and a planned in-group-vs-placebo test. **Verdict:** missing knowledge plays at most a minor part. There is no consistent in-group penalty, and glosses win nothing back on net. The one sign of knowledge is more false alarms on in-group comments, plus a post-hoc hint that the LLM's gloss changes beat random ones.
  - **Done when:**
    - The in-group split and gloss tables (from A3) each have a short reading: is the loss concentrated in in-group items, and does the gloss win back a significant part of it compared with the placebo on non-in-group items?
    - There is a one-paragraph verdict on "the accent is missing knowledge, not a different humour mechanism".
    - Error examples: about 5 per gaming community (false negatives and false positives, with in-group and non-in-group items both shown), each with a one-line explanation.
    - This is written up as the accent-analysis section of the report.

- [x] **C5. Write-up: baselines section**
  - **Status (Dec 1):** done: `report/baselines.md` (setup of RoBERTa, the zero-shot LLM and the gloss condition, plus the gap-table reading). New tables `results/gap_mcc.md` and `results/gap_diffs.md` add MCC, balanced accuracy, AUC, the F1 expected from base rate alone, gaming-minus-control differences and detector-vs-detector gap differences. **Reading:** the big drop is HaHackathon to Reddit. In MCC, gaming sits between r/Jokes and r/funny, so its lower F1 mostly reflects a lower humour rate.
  - **Done when:** the report describes how both baselines were set up and has the gap-table reading: how large the drop is, for which detector and which community, and whether r/Jokes and r/funny behave like HaHackathon or like the gaming sets.

---

## 8. Labelling (all three)

- [x] **L1. Pilot:** label `labels/pilot_<name>.csv` alone (50 rows, about 30 min). Don't discuss items until everyone is done.
  **Done when:** every row has `funny` and `ingroup` as 0/1, or `skip` in notes; the sheet is committed.
- [x] **L2. Pilot meeting:** see A2. Held briefly: the pilot was agreed fine, no rules added.
- [x] **L3. Main sheet:** label `labels/sheet_<name>.csv` (about 665 rows) in sittings of 150–250, following guide v1.
  **Done when:** no blank cells (agreement.py reports no warnings for your sheet); the sheet is committed. **Don't push a partly done main sheet.** The guide asks that nobody sees anyone else's labels until everyone has finished.
- [ ] **L4. Second labels (optional, before Dec 10):** add a second label to single-label items if time allows (D3).
  - Not planned: the group chose option (a) for low κ (see A4).

---

## 9. Report and presentation (shared)

- [ ] **R1. Report.** Each track writes its own sections: A6, B5, C4, C5. Shared: introduction, related work (proposal references [1]–[7]), limitations, conclusion.
  **Done when:**
    - All four objectives from the proposal are answered.
    - Deviations from the proposal are listed in one place: r/funny, pre-screened halves, timeline, and THInC fallback if it was used.
    - Limitations include: 2016 data only, no thread context, stripped punctuation, a small number of in-group items.
    - Every number in the text matches a file in `results/`.
- [ ] **R2. Presentation (5 minutes): a 5-slide deck and a script.** One slide per writeup section: Introduction (the problem, why it matters, what we do) · Background (prior systems, data, algorithms, how well they did) · Our approach (data, tools and algorithms, and why) · Our analysis (how we evaluate, results, why they matter) · Conclusions (what we learned, next steps, limitations). Start once the results are settled.
  **Done when:** the five slides follow that order, cover the gap table, the per-theory result and the accent test, and the script fits in 5 minutes with each person presenting part of it.

---

## 10. Housekeeping (low priority)

- [x] **H1.** README lists the run order of the scripts and where to download the raw data, since `data/raw/` is gitignored. **Done when:** a teammate can rebuild `data/clean/` from the README alone.
