### Gap table with base-rate-robust metrics

| detector | testset | n | base_rate | pred_funny | f1 | all_joke_f1 | f1_at_hh_rates | mcc | mcc_ci_low | mcc_ci_high | bal_acc | auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| thinc | hahackathon | 1000 | 0.615 | 0.642 | 0.845 | 0.762 | n/a | 0.584 | 0.531 | 0.635 | 0.788 | 0.869 |
| thinc | jokes | 296 | 0.530 | 0.706 | 0.628 | 0.693 | 0.815 | 0.062 | -0.050 | 0.173 | 0.528 | 0.583 |
| thinc | funny | 300 | 0.583 | 0.677 | 0.646 | 0.737 | 0.834 | 0.052 | -0.062 | 0.165 | 0.525 | 0.562 |
| thinc | leagueoflegends | 300 | 0.363 | 0.713 | 0.514 | 0.533 | 0.729 | 0.080 | -0.033 | 0.189 | 0.538 | 0.562 |
| thinc | dota2 | 300 | 0.387 | 0.697 | 0.511 | 0.558 | 0.744 | 0.033 | -0.080 | 0.146 | 0.515 | 0.558 |
| thinc | tf2 | 300 | 0.310 | 0.713 | 0.489 | 0.473 | 0.689 | 0.138 | 0.031 | 0.242 | 0.567 | 0.651 |
| thinc | gaming_pooled | 900 | 0.353 | 0.708 | 0.505 | 0.522 | 0.722 | 0.081 | 0.018 | 0.145 | 0.539 | 0.589 |
| roberta | hahackathon | 1000 | 0.615 | 0.615 | 0.937 | 0.762 | n/a | 0.835 | 0.800 | 0.869 | 0.918 | 0.969 |
| roberta | jokes | 296 | 0.530 | 0.584 | 0.673 | 0.693 | 0.924 | 0.264 | 0.153 | 0.372 | 0.630 | 0.681 |
| roberta | funny | 300 | 0.583 | 0.593 | 0.652 | 0.737 | 0.932 | 0.154 | 0.038 | 0.267 | 0.577 | 0.596 |
| roberta | leagueoflegends | 300 | 0.363 | 0.367 | 0.548 | 0.533 | 0.886 | 0.288 | 0.177 | 0.398 | 0.644 | 0.678 |
| roberta | dota2 | 300 | 0.387 | 0.390 | 0.498 | 0.558 | 0.893 | 0.179 | 0.065 | 0.293 | 0.590 | 0.602 |
| roberta | tf2 | 300 | 0.310 | 0.390 | 0.429 | 0.473 | 0.866 | 0.129 | 0.016 | 0.245 | 0.568 | 0.596 |
| roberta | gaming_pooled | 900 | 0.353 | 0.382 | 0.492 | 0.522 | 0.883 | 0.198 | 0.133 | 0.265 | 0.601 | 0.625 |
| llm | hahackathon | 1000 | 0.615 | 0.632 | 0.961 | 0.762 | n/a | 0.896 | 0.866 | 0.923 | 0.944 | n/a |
| llm | jokes | 296 | 0.530 | 0.686 | 0.778 | 0.693 | 0.950 | 0.471 | 0.374 | 0.566 | 0.719 | n/a |
| llm | funny | 300 | 0.583 | 0.697 | 0.745 | 0.737 | 0.957 | 0.310 | 0.202 | 0.418 | 0.645 | n/a |
| llm | leagueoflegends | 300 | 0.363 | 0.447 | 0.609 | 0.533 | 0.917 | 0.353 | 0.244 | 0.457 | 0.682 | n/a |
| llm | dota2 | 300 | 0.387 | 0.607 | 0.664 | 0.558 | 0.923 | 0.401 | 0.306 | 0.494 | 0.701 | n/a |
| llm | tf2 | 300 | 0.310 | 0.503 | 0.615 | 0.473 | 0.900 | 0.406 | 0.307 | 0.502 | 0.720 | n/a |
| llm | gaming_pooled | 900 | 0.353 | 0.519 | 0.632 | 0.522 | 0.914 | 0.386 | 0.329 | 0.444 | 0.702 | n/a |

mcc: Matthews correlation (0 = chance). bal_acc: mean of TPR and 1 - FPR. auc: from the probability score (the zero-shot LLM gives none). f1_at_hh_rates: the F1 this detector would get at this base rate if it kept its HaHackathon TPR and FPR, so f1_at_hh_rates minus f1 is the part of the gap that base rate does not explain. 10,000 bootstrap resamples, 95% percentile CIs, items resampled within each community.
