### Drop from HaHackathon to each Reddit set, by theory

| testset | theory | f1_hahackathon | f1_set | drop | drop_ci_low | drop_ci_high | lift_change | lift_change_ci_low | lift_change_ci_high |
|---|---|---|---|---|---|---|---|---|---|
| leagueoflegends | incongruity | 0.802 | 0.503 | 0.298 | 0.226 | 0.375 | -0.070 | -0.132 | -0.009 |
| leagueoflegends | surprise | 0.773 | 0.528 | 0.245 | 0.173 | 0.319 | -0.016 | -0.075 | 0.042 |
| leagueoflegends | superiority | 0.774 | 0.523 | 0.251 | 0.179 | 0.325 | -0.023 | -0.080 | 0.036 |
| leagueoflegends | relief | 0.836 | 0.503 | 0.333 | 0.266 | 0.404 | -0.105 | -0.158 | -0.055 |
| dota2 | incongruity | 0.802 | 0.500 | 0.302 | 0.230 | 0.376 | -0.098 | -0.159 | -0.039 |
| dota2 | surprise | 0.773 | 0.503 | 0.270 | 0.199 | 0.344 | -0.066 | -0.125 | -0.009 |
| dota2 | superiority | 0.774 | 0.510 | 0.265 | 0.194 | 0.338 | -0.061 | -0.120 | -0.005 |
| dota2 | relief | 0.836 | 0.533 | 0.303 | 0.236 | 0.374 | -0.099 | -0.152 | -0.047 |
| tf2 | incongruity | 0.802 | 0.464 | 0.337 | 0.263 | 0.415 | -0.049 | -0.109 | 0.011 |
| tf2 | surprise | 0.773 | 0.486 | 0.288 | 0.213 | 0.365 | 0.001 | -0.059 | 0.057 |
| tf2 | superiority | 0.774 | 0.498 | 0.276 | 0.202 | 0.353 | 0.012 | -0.046 | 0.068 |
| tf2 | relief | 0.836 | 0.479 | 0.357 | 0.287 | 0.431 | -0.069 | -0.120 | -0.021 |
| gaming_pooled | incongruity | 0.802 | 0.490 | 0.312 | 0.265 | 0.359 | -0.072 | -0.112 | -0.033 |
| gaming_pooled | surprise | 0.773 | 0.506 | 0.267 | 0.220 | 0.316 | -0.028 | -0.067 | 0.012 |
| gaming_pooled | superiority | 0.774 | 0.511 | 0.264 | 0.217 | 0.313 | -0.024 | -0.063 | 0.014 |
| gaming_pooled | relief | 0.836 | 0.506 | 0.331 | 0.287 | 0.376 | -0.091 | -0.127 | -0.056 |
| funny | incongruity | 0.802 | 0.637 | 0.165 | 0.102 | 0.228 | -0.140 | -0.200 | -0.082 |
| funny | surprise | 0.773 | 0.650 | 0.123 | 0.061 | 0.189 | -0.099 | -0.159 | -0.042 |
| funny | superiority | 0.774 | 0.695 | 0.080 | 0.021 | 0.141 | -0.055 | -0.114 | 0.001 |
| funny | relief | 0.836 | 0.653 | 0.183 | 0.125 | 0.245 | -0.159 | -0.212 | -0.108 |
| jokes | incongruity | 0.802 | 0.575 | 0.227 | 0.161 | 0.297 | -0.158 | -0.220 | -0.097 |
| jokes | surprise | 0.773 | 0.619 | 0.155 | 0.091 | 0.220 | -0.086 | -0.143 | -0.030 |
| jokes | superiority | 0.774 | 0.632 | 0.143 | 0.081 | 0.210 | -0.074 | -0.132 | -0.018 |
| jokes | relief | 0.836 | 0.631 | 0.206 | 0.146 | 0.269 | -0.137 | -0.189 | -0.087 |
| gaming_random | incongruity | 0.802 | 0.398 | 0.404 | 0.338 | 0.471 | -0.041 | -0.091 | 0.009 |
| gaming_random | surprise | 0.773 | 0.402 | 0.371 | 0.306 | 0.438 | -0.008 | -0.058 | 0.040 |
| gaming_random | superiority | 0.774 | 0.422 | 0.353 | 0.287 | 0.421 | 0.010 | -0.039 | 0.058 |
| gaming_random | relief | 0.836 | 0.392 | 0.444 | 0.382 | 0.509 | -0.081 | -0.128 | -0.035 |

10,000 bootstrap resamples, 95% percentile CIs; theory scores thresholded at 0.5; plain condition. drop = F1 on HaHackathon - F1 on the set. lift_change = lift on the set - lift on HaHackathon (a negative value is a loss beyond what the lower base rate causes). HaHackathon and the set use independent resamples.
