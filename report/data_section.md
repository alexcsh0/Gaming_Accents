# Data (draft for task A6)

> Draft status: text marked ⟨…⟩ still has to be filled in. Every number in this section must match a file in `results/` or `data/`.

## Sources

**HaHackathon** (SemEval-2021 Task 7; Meaney et al., 2021) is the training and in-domain test data for all three detectors: 8,000 training, 1,000 development and 1,000 test texts, each labelled joke or not a joke (61.5% of the test set are jokes). We took it from the THInC Zenodo record, because the CodaLab download needs approval.

**Reddit.** The test sets come from the linanqiu/reddit-dataset CSVs (MIT licence): one file per subreddit, collected in February 2016. The text is already lowercased with punctuation stripped and tokenised Treebank-style ("don't" → "do nt"). We use three gaming communities (r/leagueoflegends, r/DotA2, r/tf2) and two non-gaming controls: r/Jokes, the control named in the proposal, and r/funny, which we added (see Deviations). The dated comments span 10–17 February 2016 for the gaming sets and r/Jokes, and 1–17 February for r/funny.

**Matching the formats.** All the Reddit text is stripped, so we put HaHackathon through the same normalisation (`scripts/normalize.py`: lowercase, Treebank tokenisation, punctuation removed). Running the same function on the cleaned Reddit text again changes 0 of its 5,261 items (comments and posts), so both sources are in the same format. Every detector is trained and tested on normalised text.

## Cleaning

`scripts/clean.py` applies steps 1–3 to each subreddit file in order, and `scripts/sample.py` applies step 4:

1. Remove duplicate rows (the raw files repeat each row about 50 times): first one row per id, then one row per identical text, keeping the highest-scored copy.
2. Drop deleted or removed comments, bots (AutoModerator, usernames ending in "bot", "I am a bot" text) and comments containing links.
3. Keep comments of 6–35 words.
4. Keep comments only. `clean.py` tags each row as a comment or a post, and sampling uses comments only. Posts are a different genre, and r/Jokes posts survive only as titles, which lose the punchline.

Usernames are never written to the cleaned files.

| Step | LoL | Dota 2 | TF2 | r/Jokes | r/funny |
|---|---|---|---|---|---|
| Raw rows | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| Unique ids | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| Unique texts | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| After deleted/bot/link filter | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| 6–35 words | 1,716 | 1,076 | 513 | 337 | 1,619 |
| Comments only (usable pool) | 1,704 | 1,061 | 502 | 296 | 1,619 |

⟨Fill in the empty rows from `data/clean/cleaning_counts.csv`. To create it, run `python scripts/clean.py --counts-only` with the raw files in `data/raw/reddit/`; it does not rewrite the cleaned files.⟩

## Sampling

`scripts/sample.py` (seed 419) draws 300 comments from each of r/leagueoflegends, r/DotA2, r/tf2 and r/funny, and takes all 296 usable r/Jokes comments as a census: 1,496 items in total.

Gaming humour is sparse in a random draw, so each sampled set has two halves. The **random half** (150 comments) is drawn first from the whole pool, so it is a true random sample. The **pre-screened half** (150 comments) is then drawn from the remaining comments that a pre-screen flagged as possible humour. A comment is flagged if an LLM (Gemini `gemini-3.5-flash-lite`) says it tries to be funny, or if it contains a laughter marker. The LLM flagged 33% of r/leagueoflegends, 44% of r/DotA2, 39% of r/tf2 and 66% of r/funny. Pre-screen flags only decided which comments were sampled. They are never used as labels, and the zero-shot detector is a different model family (Claude), so it is not tested on comments its own model picked.

Pre-screening raises the share of humour, and F1 depends on that share. So we report every F1 next to the humour base rate and the F1 of labelling every item a joke, and we repeat the gap table on the random half alone (`results/gap_random.md`).

A separate 50-item pilot set (`scripts/pilot.py`) was drawn from comments outside the main sample: 10 items from each sampled community (5 flagged and 5 random, except r/tf2, whose flagged comments were all in the main sample, so its 10 are random), and 10 r/Jokes posts, because every r/Jokes comment is already in the main sample.

## Annotation

Three annotators (the authors) labelled each item with two binary questions, following a written guide:

- **funny:** is the author trying to be funny? This asks about intent, not whether the comment succeeds.
- **ingroup:** would a smart adult who has never played the game or read the subreddit need game or community knowledge to understand it? This was labelled for every item, funny or not, so that F1 can be split by in-group status.

Annotators could also tick **unsure**, and were told to **skip** comments that target a real, named person, are not in English, or can't be read after punctuation stripping. Sheets were shuffled and showed no half or pre-screen information. Nobody saw anyone else's labels until all sheets were done.

**Pilot.** All three labelled the same 50 pilot items alone. Pairwise Cohen's κ on *funny* was 0.92, 0.54 and 0.61 (Fleiss' κ 0.69); on *ingroup* it was 0.64, 0.76 and 0.80 (Fleiss' κ 0.73). Overall agreement on *funny* passed the 0.6 threshold the guide sets for starting the main round, though one pair (0.54) was below it. ⟨Add the rules the pilot meeting added, if any.⟩

**Main round.** In each community, 50 items (25 random and 25 pre-screened; 50 for r/Jokes) were labelled by all three annotators. Every other item was labelled by one annotator. Within each community these items were split about evenly between the three annotators (37–47 per annotator in each half), so that annotator and community are not confounded. Each annotator labelled 664–668 items.

## Agreement

Agreement is Fleiss' κ on the 250 items all three labelled (`results/agreement_main.md`):

| Community | κ funny | κ ingroup | Unsure | Skipped |
|---|---|---|---|---|
| r/leagueoflegends | 0.51 | 0.38 | 0.3% | 0 |
| r/DotA2 | 0.11 | 0.53 | 1.0% | 0 |
| r/tf2 | 0.29 | 0.56 | 0% | 0 |
| r/Jokes | 0.33 | −0.08 | 0.7% | 0 |
| r/funny | 0.38 | −0.06 | 0% | 0 |
| All | 0.35 | 0.67 | 0.4% | 0 |

Agreement on *funny* fell from 0.69 in the pilot to 0.35 in the main round, and no community reaches the proposal's target of 0.6. The lowest is r/DotA2 (0.11). The gold labels are therefore noisy, and 1,246 of the 1,496 items rest on a single annotator's judgement. We report this as a limitation, and we repeat the gap table on the shared items where all three annotators gave the same *funny* label (`results/gap_unanimous.md`). This subset is small: 131 items, 46 of them humorous, and only 2 humorous items in r/DotA2. So it is a direction check, read mainly on the pooled gaming row, and not a replacement for the headline numbers. ⟨Optional, after the presentation: a qualitative look at the disagreements (`labels/main_disagreements.csv`).⟩

On r/Jokes and r/funny, the *ingroup* κ is near zero even though raw agreement is high (all three agree on 39 and 42 of the 50 shared items): almost every item is labelled 0, and with such a skewed split κ is unstable.

Only one annotator used *unsure* in the main round (6 items), so the "unsure excluded" robustness table (`results/gap_no_unsure.md`) removes very few items and says little.

## Adjudication and final test set

`scripts/finalize.py` builds `data/final/testset.csv`:

- An item is dropped if any annotator marked it skip.
- Shared items take the majority of three; all other items take their single label.
- `unsure` is 1 if any annotator ticked it.

The script will not write the file while any sheet has a blank or invalid label, a missing row or an edited text.

| Test set | Items | Humorous (base rate) | Humorous, random half | In-group |
|---|---|---|---|---|
| HaHackathon test | 1,000 | 615 (61.5%) | n/a | n/a |
| r/leagueoflegends | 300 | 109 (36.3%) | 30 | 214 |
| r/DotA2 | 300 | 116 (38.7%) | 48 | 211 |
| r/tf2 | 300 | 93 (31.0%) | 34 | 181 |
| r/Jokes | 296 | 157 (53.0%) | census | 17 |
| r/funny | 300 | 175 (58.3%) | 79 | 15 |

No items were skipped. Every community has at least 60 humorous items (the proposal target), but the random halves of the gaming sets have only 30–48, so the random-half table has wide CIs.

## Ethics

The data is public and was collected in 2016. No usernames are stored or shown. Comments that target a real, named person are skipped and dropped from the test set. Examples quoted in the report are short and are not linked to an author.

## Deviations from the proposal (data)

- r/funny was added as a second, conversational non-gaming control. r/Jokes is canned setup-and-punchline humour, like HaHackathon, so without r/funny a gap against r/Jokes alone would confuse "gaming accent" with "conversational humour is harder".
- Half of each sampled set was pre-screened, so the sets are not pure random samples. Headline tables use the full sets, with a random-half robustness table.
- The proposal planned 300 r/Jokes comments; only 296 usable comments exist, so r/Jokes is a census of all of them.
- The proposal planned two annotators labelling every item. Instead, all three label 50 shared items per community and one annotator labels each other item.
- The proposal's agreement target (κ ≥ 0.6) was met in the pilot but not in the main round (see Agreement).
- ⟨Timeline: the proposal scheduled labelling for Nov 13–16.⟩
