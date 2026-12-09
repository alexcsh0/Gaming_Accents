### Theory F1 minus the F1 of labelling everything funny

| testset | theory | f1 | all_joke_f1 | lift | ci_low | ci_high |
|---|---|---|---|---|---|---|
| hahackathon | incongruity | 0.802 | 0.762 | 0.040 | 0.015 | 0.064 |
| hahackathon | surprise | 0.773 | 0.762 | 0.012 | -0.014 | 0.037 |
| hahackathon | superiority | 0.774 | 0.762 | 0.013 | -0.012 | 0.037 |
| hahackathon | relief | 0.836 | 0.762 | 0.075 | 0.050 | 0.099 |
| leagueoflegends | incongruity | 0.503 | 0.533 | -0.030 | -0.087 | 0.025 |
| leagueoflegends | surprise | 0.528 | 0.533 | -0.005 | -0.057 | 0.047 |
| leagueoflegends | superiority | 0.523 | 0.533 | -0.010 | -0.062 | 0.042 |
| leagueoflegends | relief | 0.503 | 0.533 | -0.030 | -0.077 | 0.013 |
| dota2 | incongruity | 0.500 | 0.558 | -0.058 | -0.114 | -0.004 |
| dota2 | surprise | 0.503 | 0.558 | -0.055 | -0.108 | -0.004 |
| dota2 | superiority | 0.510 | 0.558 | -0.048 | -0.102 | 0.001 |
| dota2 | relief | 0.533 | 0.558 | -0.024 | -0.071 | 0.021 |
| tf2 | incongruity | 0.464 | 0.473 | -0.009 | -0.065 | 0.045 |
| tf2 | surprise | 0.486 | 0.473 | 0.012 | -0.041 | 0.063 |
| tf2 | superiority | 0.498 | 0.473 | 0.025 | -0.027 | 0.075 |
| tf2 | relief | 0.479 | 0.473 | 0.006 | -0.038 | 0.047 |
| funny | incongruity | 0.637 | 0.737 | -0.100 | -0.156 | -0.047 |
| funny | surprise | 0.650 | 0.737 | -0.087 | -0.142 | -0.035 |
| funny | superiority | 0.695 | 0.737 | -0.042 | -0.095 | 0.009 |
| funny | relief | 0.653 | 0.737 | -0.084 | -0.131 | -0.040 |
| jokes | incongruity | 0.575 | 0.693 | -0.118 | -0.174 | -0.064 |
| jokes | surprise | 0.619 | 0.693 | -0.074 | -0.125 | -0.024 |
| jokes | superiority | 0.632 | 0.693 | -0.061 | -0.115 | -0.011 |
| jokes | relief | 0.631 | 0.693 | -0.062 | -0.108 | -0.018 |
| gaming_pooled | incongruity | 0.490 | 0.522 | -0.032 | -0.064 | -0.001 |
| gaming_pooled | surprise | 0.506 | 0.522 | -0.016 | -0.047 | 0.014 |
| gaming_pooled | superiority | 0.511 | 0.522 | -0.012 | -0.042 | 0.019 |
| gaming_pooled | relief | 0.506 | 0.522 | -0.016 | -0.043 | 0.009 |
| gaming_random | incongruity | 0.398 | 0.399 | -0.001 | -0.045 | 0.042 |
| gaming_random | surprise | 0.402 | 0.399 | 0.003 | -0.039 | 0.045 |
| gaming_random | superiority | 0.422 | 0.399 | 0.023 | -0.020 | 0.064 |
| gaming_random | relief | 0.392 | 0.399 | -0.006 | -0.046 | 0.032 |

10,000 bootstrap resamples, 95% percentile CIs; theory scores thresholded at 0.5; plain condition. lift = F1 - all_joke_f1 (same resampled items).
