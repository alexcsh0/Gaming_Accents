### In-group minus non-in-group, by half

| detector | half | f1_diff | f1_ci_low | f1_ci_high | mcc_diff | mcc_ci_low | mcc_ci_high | tpr_diff | tpr_ci_low | tpr_ci_high | fpr_diff | fpr_ci_low | fpr_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| thinc | all | 0.036 | -0.047 | 0.123 | 0.077 | -0.061 | 0.214 | 0.166 | 0.061 | 0.273 | 0.099 | 0.017 | 0.180 |
| thinc | random | 0.094 | -0.031 | 0.227 | 0.064 | -0.123 | 0.257 | 0.166 | -0.021 | 0.362 | 0.102 | -0.005 | 0.206 |
| thinc | prescreened | -0.001 | -0.105 | 0.107 | 0.105 | -0.094 | 0.303 | 0.173 | 0.049 | 0.299 | 0.087 | -0.045 | 0.220 |
| roberta | all | 0.024 | -0.074 | 0.125 | 0.008 | -0.131 | 0.146 | 0.089 | -0.028 | 0.203 | 0.070 | -0.008 | 0.148 |
| roberta | random | -0.045 | -0.207 | 0.124 | -0.132 | -0.340 | 0.071 | -0.021 | -0.226 | 0.178 | 0.118 | 0.024 | 0.214 |
| roberta | prescreened | 0.075 | -0.049 | 0.203 | 0.167 | -0.036 | 0.363 | 0.146 | 0.002 | 0.283 | -0.023 | -0.161 | 0.110 |
| llm | all | -0.074 | -0.154 | 0.009 | -0.123 | -0.243 | 0.000 | 0.003 | -0.088 | 0.099 | 0.126 | 0.044 | 0.207 |
| llm | random | 0.074 | -0.077 | 0.241 | 0.056 | -0.137 | 0.252 | 0.191 | 0.003 | 0.386 | 0.111 | 0.021 | 0.200 |
| llm | prescreened | -0.139 | -0.234 | -0.043 | -0.184 | -0.363 | 0.001 | -0.082 | -0.189 | 0.024 | 0.084 | -0.056 | 0.227 |

Plain text. Positive fpr_diff: more false alarms on in-group comments. The two groups are resampled independently. 10,000 bootstrap resamples, 95% percentile CIs, items resampled within each community.
