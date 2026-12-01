# Accent analysis: is the gaming accent missing knowledge?

If gaming humour is hard for the detectors because it leans on knowledge an
outsider lacks (champions, items, players, community memes), two things
should follow. First, the loss should be concentrated in comments that need
that knowledge (`ingroup = 1`). Second, supplying the knowledge in a short
jargon gloss should win back part of the loss on those comments, and not on
comments that never needed it (the placebo). We test both on the 900 gaming
comments, 606 of which the annotators marked in-group.

## In-group split

Tables: `results/ingroup.md`, `results/gap.md`.

The loss is not concentrated in in-group comments. Pooled over the three
gaming communities, F1 on in-group and non-in-group comments is nearly the
same for the two trained detectors (THInC 0.516 vs 0.479; RoBERTa 0.500 vs
0.476), and the zero-shot LLM does slightly *better* on non-in-group comments
(0.609 vs 0.683). None of the in-group minus non-in-group differences is
significant, pooled or per community: every 95% CI includes zero (the
largest, the LLM on Dota 2, is −0.128 [−0.253, 0.003]).

Both halves are far below HaHackathon (0.85–0.96). Even the comments an
outsider can follow lose 0.28–0.46 F1, so most of the gap exists without
any game knowledge being needed.

## Gloss test

Tables: `results/gloss.md`, `results/gloss_effects.md`.

The gloss does not win back the loss. On in-group comments, pooled F1 with
the gloss changes by +0.015 for THInC [−0.022, 0.052], −0.015 for the LLM
[−0.044, 0.016], and **−0.099** for RoBERTa [−0.158, −0.042], a significant
drop. On the placebo (non-in-group) comments, the LLM also gets significantly
worse (−0.053 [−0.085, −0.023]), and the other two change little. Of the 18
per-community comparisons, only one shows a significant gain (THInC on TF2
in-group comments, +0.061 [0.003, 0.118]), about what chance alone would
give.

`results/gloss_effects.md` shows why. The gloss mainly shifts how often a
detector says "funny", rather than fixing particular comments:

- **RoBERTa says "funny" less often.** On in-group comments with a gloss,
  its share of "funny" predictions falls from 0.43 to 0.28 and its recall
  from 0.56 to 0.35, and it also falls on non-in-group comments with a gloss
  (0.38 to 0.32). The appended definitions read like neutral dictionary
  text, which a classifier trained on short jokes treats as evidence against
  humour.
- **THInC says "funny" less often on in-group comments** (0.76 to 0.60),
  trading recall for precision with almost no net change in F1, but slightly
  more often on non-in-group comments with a gloss (0.70 to 0.75).
- **The LLM says "funny" more often**: from 0.54 to 0.67 on in-group
  comments with a gloss, and from 0.52 to 0.65 on non-in-group comments with
  a gloss. Recall on in-group comments rises (0.79 to 0.87) but precision
  falls (0.50 to 0.45), so F1 does not improve. Since the same shift happens
  on comments that did not need the knowledge, it is an effect of adding a
  gloss, not of understanding the joke.

Two checks on the design. The placebo is mostly unchanged text: 213 of the
294 non-in-group comments have no game terms, so their gloss is empty and
both conditions saw identical input. The fairer placebo is the 81
non-in-group comments that did get a gloss; there, RoBERTa and the LLM shift
the same way as on in-group comments. Second, the LLM cannot be run deterministically, so on the 299
comments with identical text in both conditions, 4 predictions (1.3%)
changed by chance alone. The shifts above are far larger than that.

## How hard is the task for people?

Table: `results/human_f1.md`.

On the 150 gaming comments all three annotators labelled, two annotators
match each other with an average F1 of only **0.547** on the humorous class
(0.41 on Dota 2), in line with the low Fleiss' κ on `funny` (0.35 overall;
`results/agreement_main.md`). Against the majority label on the same
comments, the LLM reaches 0.677, RoBERTa 0.485 and THInC 0.446. The two
numbers are not measured in quite the same way (the majority label is a
cleaner target than one annotator), so this is only a rough ceiling. Still,
it shows that much of what looks like detector error on gaming comments is
genuine ambiguity about whether the author was joking, and that the LLM agrees with
the majority at least as well as the annotators agree with each other.

## Error examples

80 of the 900 gaming comments were misclassified by all three detectors on
plain text (`results/error_pool.csv`). 65 of them are false positives (gold
"not funny", every detector "funny") and only 15 are false negatives. On
gaming comments the main failure is over-calling humour, not missing it.

For items labelled by all three annotators, the funny vote is shown.

| Community | Error | In-group | Comment | Why it was missed |
|---|---|---|---|---|
| Dota 2 | FN | yes (2/3 funny) | "here comes we lost because you did nt abandon" | Mocks a teammate's blame: abandoning a match is penalised, so blaming someone for *not* abandoning is absurd. The comment has no game terms to gloss, so the knowledge it needs was never supplied. |
| Dota 2 | FN | yes (2/3) | "its time valve starts paying him" | Ironic praise of someone in the post. The gloss can say what Valve is, but the joke lives in the thread, which no detector sees. |
| Dota 2 | FP | yes (0/3) | "well that would be a necro buff does necro need buffed we could also make invoker have extra 3 str gain …" | A balance discussion phrased as a rhetorical question; the detectors read the rhetorical tone as sarcasm. |
| Dota 2 | FP | yes | "the best part about this team is that most of the time everybody uses the same role … they are not spamming injoker" | Sincere commentary. "The best part about" plus a nickname ("injoker") looks like a set-up and punchline. |
| Dota 2 | FP | no (1/3) | "if one synchronized swimmer drowns do the others drown too" | A well-known joke that two of three annotators did not count as the author trying to be funny. The "error" here is a judgement call the annotators also split on. |
| League | FN | yes | "huni as 1 top in na lol" | Irony about a pro player's ranking. The gloss says who Huni is, but the joke needs his reputation in early 2016, which a definition does not carry. |
| League | FN | no | "can you not control your hands" | Teasing reply to a clip in the post. Out of context it reads as a plain question. |
| League | FP | yes | "i ve tried to play dota but i m extremely bad at it lol … always end up feeding the bots lol" | A sincere anecdote. Two "lol"s and self-deprecation pull every detector towards humour, though the guide treats laughter markers as reactions, not jokes. |
| League | FP | yes (1/3) | "as a yasuo main i can confirm our feeble minds ca nt handle when something does nt die in one hit …" | Self-deprecating exaggeration in a community stereotype; one annotator agreed with the detectors. Borderline, like many of the false positives. |
| League | FP | no | "i see canada was ignored again" | A dry complaint that reads like sarcasm. Without tone or thread, detectors and annotators both have to guess. |
| TF2 | FN | no | "valve plz ban developer from steam" | An absurd request (Valve runs Steam) phrased like a sincere demand, with no surface joke cues. |
| TF2 | FN | yes | "it is fine people just keep on connecting to servers where they have high ping unless valve is somehow your isp then its not fine" | A dry joke at the end of a serious explanation. The serious part dominates. |
| TF2 | FP | no | "i got kicked for saying hello" | A complaint whose short, surprising form looks like a punchline. |
| TF2 | FP | yes | "with a fists of steel contract too ouch" | Plain sympathy. Short, with "ouch", it looks like a quip. |
| TF2 | FP | no (0/3) | "wow that desperate cashgrab is so noticeable they admit it at the end" | Sincere criticism with a sarcastic surface ("wow … so noticeable"). All three annotators read it as sincere; every detector read it as sarcasm. |

Two patterns run through these. Most false positives are sincere comments in
the casual, hyperbolic register of gaming talk (rhetorical questions,
"lol", "the best part", "wow"), which the detectors take as humour cues.
Most false negatives depend on the thread or on a person's reputation, which
a jargon gloss does not supply.

## Verdict

The evidence does not support "the accent is missing knowledge". The loss is
not concentrated in comments that need game knowledge, and defining the
jargon does not win any of it back: it hurts RoBERTa, and for RoBERTa and the
LLM it moves predictions the same way on comments that never needed the
knowledge. What does separate gaming comments from HaHackathon is register
and context. The comments are conversational, full of sarcasm-like hyperbole
and laughter markers, often reply to a thread the detector cannot see, and
are humorous less than half the time. The detectors respond by over-calling
humour, and even the annotators often disagree on the same comments. In
short, the accent looks more like a different way of being funny (and of not
being funny) than a vocabulary gap.

Caveats: glosses define terms only, by design, so they test vocabulary and
not reputation or thread context. Most comments have a single label, and
agreement on `funny` is low. In-group comments outnumber the others two to
one, so the non-in-group cells are smaller and their CIs wider. The data are
from February 2016.
