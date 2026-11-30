### Robustness: random half only

| detector | testset | n | humorous | base_rate | f1 | ci_low | ci_high | all_joke_f1 | gap | gap_ci_low | gap_ci_high | few_humorous |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| roberta | hahackathon | 1000 | 615 | 0.615 | 0.937 | 0.922 | 0.950 | 0.762 | n/a | n/a | n/a | no |
| roberta | hahackathon_6to35 | 856 | 558 | 0.652 | 0.944 | 0.929 | 0.958 | 0.789 | 0.007 | -0.012 | 0.027 | no |
| roberta | jokes | 296 | 157 | 0.530 | 0.673 | 0.613 | 0.728 | 0.693 | -0.264 | -0.325 | -0.206 | no |
| roberta | funny | 150 | 79 | 0.527 | 0.594 | 0.500 | 0.678 | 0.690 | -0.343 | -0.437 | -0.256 | no |
| roberta | leagueoflegends | 150 | 30 | 0.200 | 0.432 | 0.286 | 0.568 | 0.333 | -0.504 | -0.653 | -0.369 | no |
| roberta | dota2 | 150 | 48 | 0.320 | 0.485 | 0.359 | 0.600 | 0.485 | -0.451 | -0.578 | -0.335 | no |
| roberta | tf2 | 150 | 34 | 0.227 | 0.353 | 0.217 | 0.478 | 0.370 | -0.584 | -0.720 | -0.458 | no |
| roberta | gaming_pooled | 450 | 112 | 0.249 | 0.427 | 0.351 | 0.498 | 0.399 | -0.509 | -0.587 | -0.437 | no |
| llm | hahackathon | 1000 | 615 | 0.615 | 0.961 | 0.949 | 0.971 | 0.762 | n/a | n/a | n/a | no |
| llm | hahackathon_6to35 | 856 | 558 | 0.652 | 0.965 | 0.953 | 0.975 | 0.789 | 0.004 | -0.012 | 0.019 | no |
| llm | jokes | 296 | 157 | 0.530 | 0.778 | 0.728 | 0.823 | 0.693 | -0.183 | -0.233 | -0.136 | no |
| llm | funny | 150 | 79 | 0.527 | 0.674 | 0.589 | 0.751 | 0.690 | -0.286 | -0.373 | -0.208 | no |
| llm | leagueoflegends | 150 | 30 | 0.200 | 0.493 | 0.339 | 0.629 | 0.333 | -0.468 | -0.625 | -0.332 | no |
| llm | dota2 | 150 | 48 | 0.320 | 0.650 | 0.545 | 0.741 | 0.485 | -0.310 | -0.415 | -0.218 | no |
| llm | tf2 | 150 | 34 | 0.227 | 0.598 | 0.465 | 0.712 | 0.370 | -0.363 | -0.497 | -0.248 | no |
| llm | gaming_pooled | 450 | 112 | 0.249 | 0.595 | 0.523 | 0.660 | 0.399 | -0.366 | -0.437 | -0.300 | no |

10,000 bootstrap resamples, 95% percentile CIs. Pre-screened items removed from the four sampled Reddit sets; r/Jokes is a census and HaHackathon is unchanged.
