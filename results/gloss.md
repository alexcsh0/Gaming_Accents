### Gloss test: plain vs glossed text

| detector | subset | community | n | humorous | f1_plain | plain_ci | f1_gloss | gloss_ci | gain | gain_ci_low | gain_ci_high | preds_changed | few_humorous |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| thinc | ingroup (test) | leagueoflegends | 214 | 80 | 0.544 | [0.464, 0.619] | 0.495 | [0.409, 0.574] | -0.049 | -0.121 | 0.020 | 57 | no |
| thinc | ingroup (test) | dota2 | 211 | 76 | 0.507 | [0.425, 0.582] | 0.549 | [0.462, 0.626] | 0.042 | -0.020 | 0.104 | 60 | no |
| thinc | ingroup (test) | tf2 | 181 | 54 | 0.492 | [0.404, 0.577] | 0.553 | [0.453, 0.642] | 0.061 | 0.003 | 0.118 | 54 | no |
| thinc | ingroup (test) | gaming_pooled | 606 | 210 | 0.516 | [0.468, 0.561] | 0.531 | [0.480, 0.579] | 0.015 | -0.022 | 0.052 | 171 | no |
| thinc | not ingroup (placebo) | leagueoflegends | 86 | 29 | 0.429 | [0.286, 0.554] | 0.465 | [0.324, 0.588] | 0.036 | -0.012 | 0.098 | 8 | no |
| thinc | not ingroup (placebo) | dota2 | 89 | 40 | 0.521 | [0.395, 0.636] | 0.542 | [0.413, 0.654] | 0.021 | -0.032 | 0.079 | 6 | no |
| thinc | not ingroup (placebo) | tf2 | 119 | 39 | 0.482 | [0.362, 0.593] | 0.491 | [0.374, 0.602] | 0.009 | -0.022 | 0.047 | 8 | no |
| thinc | not ingroup (placebo) | gaming_pooled | 294 | 108 | 0.479 | [0.406, 0.548] | 0.500 | [0.429, 0.568] | 0.021 | -0.006 | 0.049 | 22 | no |
| roberta | ingroup (test) | leagueoflegends | 214 | 80 | 0.549 | [0.452, 0.635] | 0.417 | [0.309, 0.517] | -0.132 | -0.229 | -0.040 | 53 | no |
| roberta | ingroup (test) | dota2 | 211 | 76 | 0.484 | [0.384, 0.578] | 0.389 | [0.281, 0.490] | -0.096 | -0.194 | 0.001 | 50 | no |
| roberta | ingroup (test) | tf2 | 181 | 54 | 0.459 | [0.349, 0.560] | 0.396 | [0.270, 0.511] | -0.063 | -0.180 | 0.050 | 48 | no |
| roberta | ingroup (test) | gaming_pooled | 606 | 210 | 0.500 | [0.443, 0.554] | 0.401 | [0.338, 0.463] | -0.099 | -0.158 | -0.042 | 151 | no |
| roberta | not ingroup (placebo) | leagueoflegends | 86 | 29 | 0.545 | [0.370, 0.692] | 0.571 | [0.400, 0.716] | 0.026 | -0.022 | 0.095 | 3 | no |
| roberta | not ingroup (placebo) | dota2 | 89 | 40 | 0.526 | [0.381, 0.652] | 0.513 | [0.364, 0.643] | -0.013 | -0.090 | 0.058 | 8 | no |
| roberta | not ingroup (placebo) | tf2 | 119 | 39 | 0.373 | [0.226, 0.505] | 0.338 | [0.190, 0.472] | -0.035 | -0.105 | 0.016 | 4 | no |
| roberta | not ingroup (placebo) | gaming_pooled | 294 | 108 | 0.476 | [0.387, 0.557] | 0.468 | [0.379, 0.549] | -0.008 | -0.047 | 0.030 | 15 | no |
| llm | ingroup (test) | leagueoflegends | 214 | 80 | 0.620 | [0.533, 0.699] | 0.606 | [0.527, 0.679] | -0.013 | -0.069 | 0.045 | 47 | no |
| llm | ingroup (test) | dota2 | 211 | 76 | 0.624 | [0.544, 0.698] | 0.615 | [0.537, 0.687] | -0.009 | -0.059 | 0.043 | 38 | no |
| llm | ingroup (test) | tf2 | 181 | 54 | 0.573 | [0.472, 0.667] | 0.547 | [0.447, 0.637] | -0.027 | -0.071 | 0.018 | 23 | no |
| llm | ingroup (test) | gaming_pooled | 606 | 210 | 0.609 | [0.561, 0.655] | 0.594 | [0.546, 0.640] | -0.015 | -0.044 | 0.016 | 108 | no |
| llm | not ingroup (placebo) | leagueoflegends | 86 | 29 | 0.576 | [0.408, 0.719] | 0.492 | [0.328, 0.636] | -0.084 | -0.154 | -0.029 | 8 | no |
| llm | not ingroup (placebo) | dota2 | 89 | 40 | 0.753 | [0.644, 0.843] | 0.701 | [0.584, 0.796] | -0.052 | -0.111 | 0.001 | 8 | no |
| llm | not ingroup (placebo) | tf2 | 119 | 39 | 0.681 | [0.562, 0.780] | 0.653 | [0.532, 0.755] | -0.028 | -0.072 | 0.007 | 5 | no |
| llm | not ingroup (placebo) | gaming_pooled | 294 | 108 | 0.683 | [0.613, 0.746] | 0.630 | [0.556, 0.695] | -0.053 | -0.085 | -0.023 | 21 | no |

10,000 bootstrap resamples, 95% percentile CIs. gain = gloss F1 minus plain F1 with a paired bootstrap (the same items resampled for both). The 'not ingroup' rows are the placebo control.
