### Predictions the gloss changed, against random changes

| detector | subset | n | to_funny | to_funny_correct | humour_rate_among_plain_not_funny | to_not | to_not_correct | f1_gain | random_gain_mean | excess_over_random | p_random_at_least |
|---|---|---|---|---|---|---|---|---|---|---|---|
| thinc | ingroup | 520 | 44 | 16 | 0.240 | 127 | 94 | 0.019 | -0.065 | 0.083 | 0.000 |
| thinc | not ingroup | 81 | 13 | 5 | 0.292 | 9 | 8 | 0.071 | -0.003 | 0.074 | 0.053 |
| roberta | ingroup | 520 | 37 | 11 | 0.266 | 114 | 65 | -0.116 | -0.136 | 0.020 | 0.261 |
| roberta | not ingroup | 81 | 5 | 2 | 0.260 | 10 | 6 | -0.033 | -0.068 | 0.035 | 0.402 |
| llm | ingroup | 520 | 86 | 19 | 0.160 | 22 | 18 | -0.017 | -0.063 | 0.046 | 0.000 |
| llm | not ingroup | 81 | 14 | 1 | 0.051 | 3 | 0 | -0.149 | -0.123 | -0.025 | 0.925 |

Glossed comments only. to_funny_correct: changes to 'funny' on humorous comments; to_not_correct: changes to 'not funny' on non-humorous comments. random_gain_mean: mean F1 change when the same numbers of predictions are changed at random within the subset (10,000 draws); excess_over_random is the actual gain minus that, and p_random_at_least the share of random draws that do at least as well.
