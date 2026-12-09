### Drop in AUC from HaHackathon to each Reddit set, by theory

| testset | theory | auc_hahackathon | auc_set | drop | drop_ci_low | drop_ci_high | vs_superiority | vs_ci_low | vs_ci_high |
|---|---|---|---|---|---|---|---|---|---|
| leagueoflegends | incongruity | 0.805 | 0.538 | 0.266 | 0.194 | 0.340 | -0.121 | -0.208 | -0.034 |
| leagueoflegends | surprise | 0.785 | 0.581 | 0.204 | 0.129 | 0.278 | -0.058 | -0.127 | 0.009 |
| leagueoflegends | superiority | 0.771 | 0.625 | 0.146 | 0.074 | 0.216 | nan | nan | nan |
| leagueoflegends | relief | 0.845 | 0.538 | 0.307 | 0.234 | 0.379 | -0.161 | -0.234 | -0.089 |
| leagueoflegends | ensemble | 0.869 | 0.562 | 0.307 | 0.235 | 0.379 | -0.161 | -0.229 | -0.095 |
| dota2 | incongruity | 0.805 | 0.529 | 0.276 | 0.203 | 0.348 | -0.074 | -0.154 | 0.007 |
| dota2 | surprise | 0.785 | 0.555 | 0.230 | 0.155 | 0.304 | -0.028 | -0.092 | 0.037 |
| dota2 | superiority | 0.771 | 0.570 | 0.202 | 0.128 | 0.274 | nan | nan | nan |
| dota2 | relief | 0.845 | 0.555 | 0.290 | 0.219 | 0.360 | -0.088 | -0.156 | -0.019 |
| dota2 | ensemble | 0.869 | 0.558 | 0.311 | 0.239 | 0.381 | -0.109 | -0.167 | -0.049 |
| tf2 | incongruity | 0.805 | 0.614 | 0.191 | 0.116 | 0.269 | -0.081 | -0.171 | 0.009 |
| tf2 | surprise | 0.785 | 0.615 | 0.170 | 0.096 | 0.246 | -0.061 | -0.129 | 0.009 |
| tf2 | superiority | 0.771 | 0.662 | 0.110 | 0.038 | 0.185 | nan | nan | nan |
| tf2 | relief | 0.845 | 0.622 | 0.223 | 0.152 | 0.298 | -0.113 | -0.187 | -0.037 |
| tf2 | ensemble | 0.869 | 0.651 | 0.217 | 0.146 | 0.292 | -0.108 | -0.176 | -0.040 |
| gaming_pooled | incongruity | 0.805 | 0.559 | 0.246 | 0.198 | 0.294 | -0.093 | -0.148 | -0.037 |
| gaming_pooled | surprise | 0.785 | 0.582 | 0.203 | 0.155 | 0.252 | -0.051 | -0.094 | -0.008 |
| gaming_pooled | superiority | 0.771 | 0.619 | 0.152 | 0.104 | 0.200 | nan | nan | nan |
| gaming_pooled | relief | 0.845 | 0.569 | 0.276 | 0.230 | 0.323 | -0.124 | -0.171 | -0.077 |
| gaming_pooled | ensemble | 0.869 | 0.589 | 0.280 | 0.236 | 0.325 | -0.128 | -0.169 | -0.086 |
| funny | incongruity | 0.805 | 0.536 | 0.269 | 0.196 | 0.341 | -0.148 | -0.225 | -0.070 |
| funny | surprise | 0.785 | 0.576 | 0.209 | 0.138 | 0.281 | -0.088 | -0.146 | -0.030 |
| funny | superiority | 0.771 | 0.650 | 0.121 | 0.052 | 0.191 | nan | nan | nan |
| funny | relief | 0.845 | 0.542 | 0.303 | 0.232 | 0.372 | -0.181 | -0.251 | -0.113 |
| funny | ensemble | 0.869 | 0.562 | 0.307 | 0.237 | 0.376 | -0.186 | -0.245 | -0.129 |
| jokes | incongruity | 0.805 | 0.514 | 0.291 | 0.221 | 0.363 | -0.104 | -0.182 | -0.027 |
| jokes | surprise | 0.785 | 0.589 | 0.196 | 0.128 | 0.266 | -0.009 | -0.068 | 0.049 |
| jokes | superiority | 0.771 | 0.584 | 0.187 | 0.117 | 0.257 | nan | nan | nan |
| jokes | relief | 0.845 | 0.599 | 0.246 | 0.176 | 0.315 | -0.058 | -0.125 | 0.009 |
| jokes | ensemble | 0.869 | 0.583 | 0.286 | 0.218 | 0.354 | -0.098 | -0.157 | -0.041 |
| gaming_random | incongruity | 0.805 | 0.579 | 0.225 | 0.160 | 0.289 | -0.077 | -0.152 | -0.000 |
| gaming_random | surprise | 0.785 | 0.605 | 0.180 | 0.112 | 0.249 | -0.032 | -0.089 | 0.025 |
| gaming_random | superiority | 0.771 | 0.623 | 0.149 | 0.079 | 0.217 | nan | nan | nan |
| gaming_random | relief | 0.845 | 0.586 | 0.259 | 0.190 | 0.328 | -0.110 | -0.177 | -0.045 |
| gaming_random | ensemble | 0.869 | 0.604 | 0.265 | 0.199 | 0.330 | -0.116 | -0.173 | -0.061 |

10,000 bootstrap resamples, 95% percentile CIs; theory scores thresholded at 0.5; plain condition. drop = AUC on HaHackathon - AUC on the set (independent resamples). vs_superiority = superiority's drop minus this theory's drop (same resamples for all four theories); negative means superiority loses less.
