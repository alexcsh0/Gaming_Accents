### THInC feature and theory-score shift vs HaHackathon

| theory | testset | mean_abs_smd | share_ci_excl_0 | mean_prob | mean_prob_haha | prob_diff | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|
| incongruity | leagueoflegends | 0.105 | 0.375 | 0.574 | 0.594 | -0.020 | -0.055 | 0.015 |
| incongruity | dota2 | 0.119 | 0.500 | 0.590 | 0.594 | -0.004 | -0.037 | 0.029 |
| incongruity | tf2 | 0.120 | 0.250 | 0.569 | 0.594 | -0.025 | -0.059 | 0.008 |
| incongruity | jokes | 0.172 | 0.500 | 0.574 | 0.594 | -0.020 | -0.055 | 0.014 |
| incongruity | funny | 0.197 | 0.750 | 0.566 | 0.594 | -0.028 | -0.063 | 0.006 |
| surprise | leagueoflegends | 0.171 | 0.500 | 0.579 | 0.589 | -0.010 | -0.042 | 0.021 |
| surprise | dota2 | 0.234 | 0.625 | 0.611 | 0.589 | 0.022 | -0.011 | 0.054 |
| surprise | tf2 | 0.163 | 0.500 | 0.588 | 0.589 | -0.001 | -0.032 | 0.029 |
| surprise | jokes | 0.304 | 0.875 | 0.599 | 0.589 | 0.010 | -0.024 | 0.043 |
| surprise | funny | 0.264 | 0.625 | 0.584 | 0.589 | -0.005 | -0.040 | 0.029 |
| superiority | leagueoflegends | 0.219 | 0.750 | 0.602 | 0.606 | -0.005 | -0.036 | 0.026 |
| superiority | dota2 | 0.357 | 1 | 0.609 | 0.606 | 0.003 | -0.029 | 0.035 |
| superiority | tf2 | 0.235 | 0.625 | 0.571 | 0.606 | -0.036 | -0.067 | -0.004 |
| superiority | jokes | 0.406 | 1 | 0.585 | 0.606 | -0.021 | -0.053 | 0.011 |
| superiority | funny | 0.416 | 0.875 | 0.569 | 0.606 | -0.037 | -0.070 | -0.004 |
| relief | leagueoflegends | 0.228 | 0.875 | 0.654 | 0.595 | 0.059 | 0.023 | 0.095 |
| relief | dota2 | 0.215 | 0.625 | 0.647 | 0.595 | 0.051 | 0.016 | 0.087 |
| relief | tf2 | 0.220 | 0.500 | 0.647 | 0.595 | 0.052 | 0.017 | 0.087 |
| relief | jokes | 0.250 | 0.625 | 0.655 | 0.595 | 0.059 | 0.023 | 0.095 |
| relief | funny | 0.233 | 0.625 | 0.632 | 0.595 | 0.036 | -0.000 | 0.073 |

Top 8 features per theory by importance. mean_abs_smd: mean absolute standardised mean difference of those features vs HaHackathon; share_ci_excl_0: share of them whose CI excludes 0. prob_diff: the theory's mean probability on the set minus on HaHackathon, with a 95% CI. Notes: plain condition; HaHackathon test n=1000; CIs not adjusted for multiple comparisons; interaction-term importance and contribution split equally between the two features.
