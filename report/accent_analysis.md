# Accent analysis: is the gaming accent missing knowledge?

If gaming humour is hard for the detectors because it leans on knowledge an
outsider lacks (champions, items, players, community memes), two things
should follow. First, detectors should do worse on comments that need that
knowledge (`ingroup = 1`) than on comments that don't. Second, supplying the
knowledge in a short jargon gloss should help more on in-group comments than
on comments that never needed it (the placebo). We test both on the 900
gaming comments, 606 of which the annotators marked in-group.

F1 depends on how often comments are humorous, and that rate differs between
the groups we compare, so we also report MCC (0 = chance), which depends much
less on it. Two of the detectors are close to chance on gaming comments:
THInC has MCC 0.11 on in-group and 0.04 on non-in-group comments, and RoBERTa
0.20 and 0.20 (`results/ingroup_rates.md`). Their in-group comparison
therefore says little, and the zero-shot LLM (MCC 0.35 and 0.47) carries
most of the test.

## In-group split

Tables: `results/ingroup.md`, `results/ingroup_rates.md`, `results/ingroup_diffs.md`.

There is no consistent in-group penalty. Pooled over the three gaming
communities, F1 on in-group and non-in-group comments is about the same for
THInC (0.516 vs 0.479) and RoBERTa (0.500 vs 0.476). For the LLM, in-group F1
is lower (0.609 vs 0.683; difference −0.074 [−0.154, 0.009]), the direction
the knowledge story predicts, but the difference is not significant, and the
CIs are wide enough that an in-group penalty of up to about 0.15 F1 cannot be
ruled out.

The LLM's pooled penalty comes entirely from the pre-screened half of the
sample. There, non-in-group comments are more often humorous than in-group
ones (53% vs 43%), and the LLM does worse on in-group comments (F1 −0.139
[−0.234, −0.043]). In the random half, where the pre-screen plays no part,
the sign reverses (F1 +0.074 [−0.077, 0.241]). RoBERTa's difference also
changes sign between the halves, and THInC's is never significant, so the
pooled split mixes two sampling processes and shows no penalty that holds
across them.

What does differ consistently is the false-alarm rate. Every detector flags
more non-humorous in-group comments as funny: the false-positive rate is
higher on in-group comments by 0.10 for THInC [0.02, 0.18] and 0.13 for the
LLM [0.04, 0.21], and by 0.12 for RoBERTa in the random half [0.02, 0.21]
(0.07 pooled, not significant). Their recall is the same or higher on
in-group comments, so F1 hides the effect.
Game jargon seems to make sincere comments look like jokes, rather than
making jokes harder to spot.

Most of the gap exists without any game knowledge being needed. On
non-in-group gaming comments, MCC is 0.04 (THInC), 0.20 (RoBERTa) and 0.47
(LLM), against 0.58, 0.84 and 0.90 on HaHackathon (`results/gap_mcc.md`). F1
falls by 0.28–0.46 on those comments, part of which is the lower humour rate.

## Gloss test

Tables: `results/gloss.md`, `results/gloss_did.md`, `results/gloss_flips.md`,
`results/gloss_effects.md`.

On net, the gloss wins back none of the loss. On in-group comments, pooled F1
with the gloss changes by +0.015 for THInC [−0.022, 0.052], −0.015 for the LLM
[−0.044, 0.016] and **−0.099** for RoBERTa [−0.158, −0.042], a significant
drop. The planned comparison with the placebo, gain on in-group comments
minus gain on non-in-group comments, is not significant for THInC (−0.005)
or the LLM (+0.038 [−0.004, 0.081]), and goes the wrong way for RoBERTa
(−0.091 [−0.161, −0.022]). Of the 18 per-community comparisons in
`results/gloss.md`, three are significant at the 95% level (one gain, THInC
on TF2 in-group comments; two drops, RoBERTa on League in-group comments and
the LLM on League placebo comments), close to what chance alone gives, so
we read only the pooled rows.

`results/gloss_effects.md` shows what the gloss does instead. It mainly
shifts how often a detector says "funny":

- **RoBERTa says "funny" less often.** On in-group comments with a gloss,
  its share of "funny" predictions falls from 0.43 to 0.28 and its recall
  from 0.56 to 0.35, and it also falls on non-in-group comments with a gloss
  (0.38 to 0.32). The appended definitions read like neutral dictionary
  text, which a classifier trained on short jokes treats as evidence against
  humour.
- **THInC says "funny" less often on in-group comments with a gloss** (0.76
  to 0.60), trading recall for precision with little net change in F1, but
  slightly more often on non-in-group comments with a gloss (0.70 to 0.75).
- **The LLM says "funny" more often**: from 0.54 to 0.67 on in-group
  comments with a gloss, and from 0.52 to 0.65 on non-in-group comments with
  a gloss. Since the same shift happens on comments that did not need the
  knowledge, most of it is an effect of adding a gloss, probably of its
  format: the gloss is appended after the word "context", and the LLM is not
  told that it is helper text rather than part of the comment.

There is one sign that the definitions carry some usable knowledge. The
placebo is mostly unchanged text (213 of the 294 non-in-group comments have
nothing to gloss), so the fairer placebo is the 81 non-in-group comments
that did get a gloss. Compared with those, the LLM's F1 falls much less on
glossed in-group comments (−0.017 against −0.149; difference +0.132 [0.037,
0.232]). Part of this is arithmetic: the LLM had already found 24 of the 26
humorous placebo comments, so extra "funny" calls there could only add false
alarms. A second check compares the predictions the gloss changed with
changing the same number of predictions at random (`results/gloss_flips.md`).
On glossed in-group comments, the changes made by THInC and the LLM are
better than random ones (F1 +0.083 and +0.046 above random, p < 0.001), mostly
because they withdraw false alarms (94 of THInC's 127 and 18 of the LLM's 22
changes to "not funny" were correct). On the glossed placebo comments, the
LLM's changes are no better than random, while THInC's are nearly as much
better than random as on in-group comments (p = 0.053), so for THInC the
signal is not specific to in-group comments. RoBERTa's changes are no better
than random in either group. This signal was found after the planned test, and it rests
on 81 placebo comments with only 17 changed LLM predictions, so we treat it
as a hint rather than a result.

Two checks on the design. The LLM cannot be run deterministically: on the
299 comments with identical text in both conditions, 4 predictions (1.3%)
changed by chance alone, far fewer than the changes above. And a stronger
placebo would give the same in-group comments a mismatched gloss taken from
another comment; we did not run one.

## How hard is the task for people?

Tables: `results/human_f1.md`, `results/human_compare.md`.

On the 150 gaming comments all three annotators labelled, two annotators
match each other with an average F1 of only **0.547** on the humorous class
(0.41 on Dota 2), in line with the low Fleiss' κ on `funny` (0.35 overall;
`results/agreement_main.md`). Measured the same way, against each annotator
in turn, the LLM reaches 0.637, which is 0.090 above the annotator pairs
[0.031, 0.149]. RoBERTa (0.445) and THInC (0.482) fall below them. For the
LLM, much of the remaining error is ambiguity the annotators share: its
error rate against the majority label is 0.20 on comments all three agreed
on and 0.38 on split ones. For THInC (0.51 and 0.59) ambiguity explains
little of its error, and RoBERTa (0.29 and 0.39) sits in between.

## Error examples

80 of the 900 gaming comments were misclassified by all three detectors on
plain text (`results/error_pool.csv`), 65 of them false positives. That
share is largely by construction: THInC says "funny" to 71% of gaming
comments. Across all comments, THInC and the LLM over-call humour (396 and
219 false positives against 77 and 70 false negatives), while RoBERTa's
errors are roughly balanced (181 against 155).

The examples below were picked by hand from that pool to cover both error
types, and in-group and non-in-group comments, in each community where the
pool has them (it has no non-in-group false negatives for Dota 2). They
illustrate patterns; they are not a random sample. The explanations are our
reading of each comment, and for single-labelled comments they rest on one
annotator's label. For items labelled by all three annotators, the funny vote
is shown.

| Community | Error | In-group | Comment | Why it was missed |
|---|---|---|---|---|
| Dota 2 | FN | yes (2/3 funny) | "here comes we lost because you did nt abandon" | Mocks a teammate's blame: abandoning a match is penalised, so blaming someone for *not* abandoning is absurd. The comment has no game terms to gloss, so the knowledge it needs was never supplied. |
| Dota 2 | FN | yes (2/3) | "its time valve starts paying him" | Ironic praise of someone in the post. The gloss can say what Valve is, but the joke lives in the thread, which no detector sees. |
| Dota 2 | FP | yes (0/3) | "well that would be a necro buff does necro need buffed we could also make invoker have extra 3 str gain …" | A balance discussion phrased as a rhetorical question; the detectors read the rhetorical tone as sarcasm. |
| Dota 2 | FP | yes | "the best part about this team is that most of the time everybody uses the same role … they are not spamming injoker" | Sincere commentary. "The best part about" plus a nickname ("injoker") looks like a set-up and punchline. |
| Dota 2 | FP | no (1/3) | "if one synchronized swimmer drowns do the others drown too" | A well-known joke that two of three annotators did not count as the author trying to be funny. The "error" here is a judgement call the annotators also split on. |
| League | FN | yes | "huni as 1 top in na lol" | Labelled funny by its one annotator, presumably as irony about his ranking; it may be sincere, since Huni had just joined a leading NA team. Either reading needs his early-2016 reputation, which a definition does not carry. |
| League | FN | no | "can you not control your hands" | Read as teasing about a clip in the post. Out of context it reads as a plain question. |
| League | FP | yes | "i ve tried to play dota but i m extremely bad at it lol … always end up feeding the bots lol" | A sincere anecdote. Two "lol"s and self-deprecation pull every detector towards humour, though the guide treats laughter markers as reactions, not jokes. |
| League | FP | yes (1/3) | "as a yasuo main i can confirm our feeble minds ca nt handle when something does nt die in one hit …" | Self-deprecating exaggeration about a community stereotype; one annotator agreed with the detectors. Borderline, like many of the false positives. |
| League | FP | no | "i see canada was ignored again" | A dry complaint that reads like sarcasm. Without tone or thread, detectors and annotators both have to guess. |
| TF2 | FN | no | "valve plz ban developer from steam" | Read as an absurd request (Valve runs Steam) phrased like a sincere demand, with no surface joke cues. |
| TF2 | FN | yes | "it is fine people just keep on connecting to servers where they have high ping unless valve is somehow your isp then its not fine" | A dry joke at the end of a serious explanation. The serious part dominates. |
| TF2 | FP | no | "i got kicked for saying hello" | A complaint whose short, surprising form looks like a punchline. |
| TF2 | FP | yes | "with a fists of steel contract too ouch" | Plain sympathy. Short, with "ouch", it looks like a quip. |
| TF2 | FP | no (0/3) | "wow that desperate cashgrab is so noticeable they admit it at the end" | Sincere criticism with a sarcastic surface ("wow … so noticeable"). All three annotators read it as sincere; every detector read it as sarcasm. |

Two patterns run through these examples. Many false positives are sincere
comments in the casual, hyperbolic register of gaming talk (rhetorical
questions, "lol", "the best part", "wow"). Many false negatives depend on
the thread or on a person's reputation, which a jargon gloss does not
supply. We did not measure either pattern directly.

## Verdict

The evidence does not support the strong form of "the accent is missing
knowledge", but it does not rule knowledge out. Against it: most of the gap
exists on comments that need no game knowledge (the LLM's MCC is 0.47 on
them, against 0.90 on HaHackathon). In the random half of the sample, where
the pre-screen plays no part, no detector does worse on in-group comments;
the LLM's pooled in-group penalty comes from the pre-screened half. Defining
the jargon wins back none of the loss on net: it costs RoBERTa 0.10 F1 on
in-group comments, and it makes the LLM say "funny" about 13 points more
often on in-group and non-in-group comments alike, an effect of adding a
gloss rather than of understanding it. For it, in a smaller way: all
three detectors raise more false alarms on in-group comments (significantly
for THInC and the LLM, and for RoBERTa in the random half), so jargon seems
to make sincere comments look like jokes. And for the LLM, the predictions
the gloss changes on in-group comments are right more often than random
changes would be, mostly by withdrawing false alarms, which does not happen
on glossed placebo comments. That signal
rests on few placebo comments and was found after the planned test, so we
treat it as a hint. In short, missing knowledge plays at most a minor part,
and it shows up as false alarms rather than missed jokes. The error examples
suggest that conversational register and missing thread context account for
much of the rest, though we did not test this directly.

Caveats. Glosses define terms only, by design, so they test vocabulary and
not reputation or thread context. The gloss was appended as if it were part
of the comment, so the gloss test measures definitions together with a
change of format. The in-group comparison differs between the random and
pre-screened halves. The two trained detectors are close to chance on gaming
comments, so only the LLM's split is informative. Agreement on `ingroup` in
the gaming sets is only moderate (κ 0.38–0.56), which shrinks any in-group
difference.
Most comments have a single label, and agreement on `funny` is low.
In-group comments outnumber the others two to one, so the non-in-group cells
are smaller and their CIs wider. The data are from February 2016.
