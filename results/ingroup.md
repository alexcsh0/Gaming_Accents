### In-group split (plain text)

| detector | community | n_in | humorous_in | f1_in | ci_low_in | ci_high_in | n_out | humorous_out | f1_out | ci_low_out | ci_high_out | diff_in_minus_out | diff_ci_low | diff_ci_high | few_humorous |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| roberta | leagueoflegends | 214 | 80 | 0.549 | 0.452 | 0.635 | 86 | 29 | 0.545 | 0.367 | 0.692 | 0.003 | -0.174 | 0.197 | no |
| roberta | dota2 | 211 | 76 | 0.484 | 0.383 | 0.575 | 89 | 40 | 0.526 | 0.377 | 0.651 | -0.042 | -0.207 | 0.132 | no |
| roberta | tf2 | 181 | 54 | 0.459 | 0.348 | 0.559 | 119 | 39 | 0.373 | 0.226 | 0.506 | 0.086 | -0.085 | 0.263 | no |
| roberta | gaming_pooled | 606 | 210 | 0.500 | 0.444 | 0.555 | 294 | 108 | 0.476 | 0.388 | 0.554 | 0.024 | -0.073 | 0.127 | no |
| llm | leagueoflegends | 214 | 80 | 0.620 | 0.534 | 0.699 | 86 | 29 | 0.576 | 0.413 | 0.714 | 0.043 | -0.119 | 0.224 | no |
| llm | dota2 | 211 | 76 | 0.624 | 0.542 | 0.699 | 89 | 40 | 0.753 | 0.643 | 0.841 | -0.128 | -0.253 | 0.003 | no |
| llm | tf2 | 181 | 54 | 0.573 | 0.471 | 0.663 | 119 | 39 | 0.681 | 0.562 | 0.783 | -0.108 | -0.252 | 0.042 | no |
| llm | gaming_pooled | 606 | 210 | 0.609 | 0.558 | 0.655 | 294 | 108 | 0.683 | 0.613 | 0.747 | -0.074 | -0.156 | 0.009 | no |

10,000 bootstrap resamples, 95% percentile CIs. few_humorous: fewer than 20 humorous items in a cell.
