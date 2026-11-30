### Robustness: items all three annotators agreed on

| detector | testset | n | humorous | base_rate | f1 | ci_low | ci_high | all_joke_f1 | gap | gap_ci_low | gap_ci_high | few_humorous |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| roberta | hahackathon | 1000 | 615 | 0.615 | 0.937 | 0.922 | 0.950 | 0.762 | n/a | n/a | n/a | no |
| roberta | hahackathon_6to35 | 856 | 558 | 0.652 | 0.944 | 0.930 | 0.958 | 0.789 | 0.007 | -0.012 | 0.027 | no |
| roberta | jokes | 25 | 11 | 0.440 | 0.833 | 0.625 | 0.963 | 0.611 | -0.103 | -0.310 | 0.029 | yes |
| roberta | funny | 27 | 16 | 0.593 | 0.606 | 0.385 | 0.778 | 0.744 | -0.331 | -0.557 | -0.156 | yes |
| roberta | leagueoflegends | 33 | 10 | 0.303 | 0.727 | 0.462 | 0.909 | 0.465 | -0.209 | -0.474 | -0.027 | yes |
| roberta | dota2 | 20 | 2 | 0.100 | 0.000 | 0.000 | 0.000 | 0.182 | -0.937 | -0.950 | -0.922 | yes |
| roberta | tf2 | 26 | 7 | 0.269 | 0.267 | 0.000 | 0.545 | 0.424 | -0.670 | -0.943 | -0.388 | yes |
| roberta | gaming_pooled | 79 | 19 | 0.241 | 0.465 | 0.278 | 0.630 | 0.388 | -0.471 | -0.660 | -0.305 | yes |
| llm | hahackathon | 1000 | 615 | 0.615 | 0.961 | 0.949 | 0.971 | 0.762 | n/a | n/a | n/a | no |
| llm | hahackathon_6to35 | 856 | 558 | 0.652 | 0.965 | 0.953 | 0.975 | 0.789 | 0.004 | -0.011 | 0.019 | no |
| llm | jokes | 25 | 11 | 0.440 | 0.880 | 0.714 | 1 | 0.611 | -0.081 | -0.249 | 0.039 | yes |
| llm | funny | 27 | 16 | 0.593 | 0.865 | 0.727 | 0.970 | 0.744 | -0.096 | -0.237 | 0.005 | yes |
| llm | leagueoflegends | 33 | 10 | 0.303 | 0.833 | 0.632 | 0.966 | 0.465 | -0.127 | -0.334 | 0.005 | yes |
| llm | dota2 | 20 | 2 | 0.100 | 0.364 | 0.000 | 0.667 | 0.182 | -0.597 | -0.965 | -0.288 | yes |
| llm | tf2 | 26 | 7 | 0.269 | 0.737 | 0.444 | 0.929 | 0.424 | -0.224 | -0.513 | -0.032 | yes |
| llm | gaming_pooled | 79 | 19 | 0.241 | 0.704 | 0.556 | 0.825 | 0.388 | -0.257 | -0.406 | -0.135 | yes |

10,000 bootstrap resamples, 95% percentile CIs. Reddit sets restricted to the shared items where all three annotators gave the same funny label; HaHackathon is unchanged. These subsets are small: read the few_humorous flag and the CI widths before the F1s.
