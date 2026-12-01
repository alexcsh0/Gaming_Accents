### Gaming vs the controls, and gaps compared between detectors

| comparison | detector | f1_diff | f1_ci_low | f1_ci_high | all_joke_f1_diff | mcc_diff | mcc_ci_low | mcc_ci_high |
|---|---|---|---|---|---|---|---|---|
| gaming_pooled - jokes | thinc | -0.124 | -0.191 | -0.052 | -0.171 | 0.020 | -0.110 | 0.149 |
| gaming_pooled - funny | thinc | -0.141 | -0.209 | -0.073 | -0.215 | 0.030 | -0.103 | 0.160 |
| gaming_pooled - jokes | roberta | -0.180 | -0.253 | -0.103 | -0.171 | -0.066 | -0.190 | 0.065 |
| gaming_pooled - funny | roberta | -0.159 | -0.232 | -0.084 | -0.215 | 0.045 | -0.083 | 0.172 |
| gaming_pooled - jokes | llm | -0.146 | -0.208 | -0.084 | -0.171 | -0.085 | -0.197 | 0.027 |
| gaming_pooled - funny | llm | -0.113 | -0.175 | -0.049 | -0.215 | 0.076 | -0.047 | 0.199 |
| gaming gap: llm - thinc | llm vs thinc | 0.011 | -0.036 | 0.058 | n/a | n/a | n/a | n/a |
| gaming gap: llm - roberta | llm vs roberta | 0.115 | 0.062 | 0.169 | n/a | n/a | n/a | n/a |
| gaming gap: thinc - roberta | thinc vs roberta | 0.104 | 0.056 | 0.152 | n/a | n/a | n/a | n/a |

First rows: pooled gaming minus a control set (independent resamples). all_joke_f1_diff is the change in F1 of calling everything a joke, i.e. the part a base-rate change alone produces. Last rows: pooled gaming gap from HaHackathon (gaming F1 minus HaHackathon F1) for one detector minus another, with the same items resampled for both. 10,000 bootstrap resamples, 95% percentile CIs, items resampled within each community.
