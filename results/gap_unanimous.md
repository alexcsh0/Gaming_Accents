### Robustness: items all three annotators agreed on

| detector | testset | n | humorous | base_rate | f1 | ci_low | ci_high | all_joke_f1 | gap | gap_ci_low | gap_ci_high | few_humorous |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| thinc | hahackathon | 1000 | 615 | 0.615 | 0.845 | 0.823 | 0.866 | 0.762 | n/a | n/a | n/a | no |
| thinc | hahackathon_6to35 | 856 | 558 | 0.652 | 0.855 | 0.833 | 0.877 | 0.789 | 0.011 | -0.020 | 0.041 | no |
| thinc | jokes | 25 | 11 | 0.440 | 0.714 | 0.480 | 0.880 | 0.611 | -0.131 | -0.360 | 0.036 | yes |
| thinc | funny | 27 | 16 | 0.593 | 0.769 | 0.606 | 0.894 | 0.744 | -0.076 | -0.244 | 0.053 | yes |
| thinc | leagueoflegends | 33 | 10 | 0.303 | 0.414 | 0.167 | 0.625 | 0.465 | -0.431 | -0.679 | -0.220 | yes |
| thinc | dota2 | 20 | 2 | 0.100 | 0.267 | 0.000 | 0.556 | 0.182 | -0.578 | -0.853 | -0.295 | yes |
| thinc | tf2 | 26 | 7 | 0.269 | 0.500 | 0.222 | 0.720 | 0.424 | -0.345 | -0.622 | -0.121 | yes |
| thinc | gaming_pooled | 79 | 19 | 0.241 | 0.412 | 0.262 | 0.551 | 0.388 | -0.433 | -0.584 | -0.293 | yes |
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
