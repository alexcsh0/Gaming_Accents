### Detectors vs annotators on the 150 shared gaming comments

| detector | n | f1_vs_majority | f1_vs_each_annotator | human_pair_f1 | lead_over_pairs | lead_ci_low | lead_ci_high | n_unanimous | error_rate_unanimous | n_split | error_rate_split |
|---|---|---|---|---|---|---|---|---|---|---|---|
| thinc | 150 | 0.446 | 0.482 | 0.547 | -0.066 | -0.152 | 0.019 | 79 | 0.506 | 71 | 0.592 |
| roberta | 150 | 0.485 | 0.445 | 0.547 | -0.102 | -0.206 | -0.002 | 79 | 0.291 | 71 | 0.394 |
| llm | 150 | 0.677 | 0.637 | 0.547 | 0.090 | 0.031 | 0.149 | 79 | 0.203 | 71 | 0.380 |

f1_vs_each_annotator: mean F1 of the detector against each annotator in turn, measured the same way as human_pair_f1 (mean over the three annotator pairs). lead_over_pairs: the difference. Error rates are against the majority label, on comments all three annotators labelled the same (unanimous) or not (split). 10,000 bootstrap resamples, 95% percentile CIs, items resampled within each community.
