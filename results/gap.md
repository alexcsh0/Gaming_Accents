### Gap table: F1 (humorous class), full test sets

| detector | testset | n | humorous | base_rate | f1 | ci_low | ci_high | all_joke_f1 | gap | gap_ci_low | gap_ci_high | few_humorous |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| roberta | hahackathon | 1000 | 615 | 0.615 | 0.937 | 0.922 | 0.950 | 0.762 | n/a | n/a | n/a | no |
| roberta | hahackathon_6to35 | 856 | 558 | 0.652 | 0.944 | 0.930 | 0.957 | 0.789 | 0.007 | -0.012 | 0.028 | no |
| roberta | jokes | 296 | 157 | 0.530 | 0.673 | 0.611 | 0.728 | 0.693 | -0.264 | -0.327 | -0.206 | no |
| roberta | funny | 300 | 175 | 0.583 | 0.652 | 0.593 | 0.707 | 0.737 | -0.285 | -0.346 | -0.228 | no |
| roberta | leagueoflegends | 300 | 109 | 0.363 | 0.548 | 0.467 | 0.623 | 0.533 | -0.389 | -0.470 | -0.311 | no |
| roberta | dota2 | 300 | 116 | 0.387 | 0.498 | 0.417 | 0.575 | 0.558 | -0.439 | -0.521 | -0.362 | no |
| roberta | tf2 | 300 | 93 | 0.310 | 0.429 | 0.342 | 0.509 | 0.473 | -0.508 | -0.595 | -0.425 | no |
| roberta | gaming_pooled | 900 | 318 | 0.353 | 0.492 | 0.444 | 0.538 | 0.522 | -0.444 | -0.495 | -0.397 | no |
| llm | hahackathon | 1000 | 615 | 0.615 | 0.961 | 0.949 | 0.971 | 0.762 | n/a | n/a | n/a | no |
| llm | hahackathon_6to35 | 856 | 558 | 0.652 | 0.965 | 0.953 | 0.975 | 0.789 | 0.004 | -0.012 | 0.019 | no |
| llm | jokes | 296 | 157 | 0.530 | 0.778 | 0.728 | 0.823 | 0.693 | -0.183 | -0.234 | -0.136 | no |
| llm | funny | 300 | 175 | 0.583 | 0.745 | 0.694 | 0.791 | 0.737 | -0.216 | -0.268 | -0.169 | no |
| llm | leagueoflegends | 300 | 109 | 0.363 | 0.609 | 0.530 | 0.677 | 0.533 | -0.352 | -0.430 | -0.282 | no |
| llm | dota2 | 300 | 116 | 0.387 | 0.664 | 0.599 | 0.724 | 0.558 | -0.296 | -0.363 | -0.236 | no |
| llm | tf2 | 300 | 93 | 0.310 | 0.615 | 0.541 | 0.685 | 0.473 | -0.346 | -0.421 | -0.276 | no |
| llm | gaming_pooled | 900 | 318 | 0.353 | 0.632 | 0.591 | 0.670 | 0.522 | -0.329 | -0.372 | -0.289 | no |

10,000 bootstrap resamples, 95% percentile CIs. gap = F1 minus HaHackathon F1 (independent resamples). all_joke_f1 is the F1 of labelling every item a joke. hahackathon_6to35: HaHackathon items of 6-35 words.
