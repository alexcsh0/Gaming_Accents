### Gloss gain on in-group comments minus gain on non-in-group comments

| detector | items | n_ingroup | n_not_ingroup | gain_ingroup | gain_not_ingroup | did | did_ci_low | did_ci_high |
|---|---|---|---|---|---|---|---|---|
| thinc | all gaming comments | 606 | 294 | 0.015 | 0.021 | -0.005 | -0.053 | 0.041 |
| thinc | glossed comments only | 520 | 81 | 0.019 | 0.071 | -0.052 | -0.159 | 0.051 |
| roberta | all gaming comments | 606 | 294 | -0.099 | -0.008 | -0.091 | -0.161 | -0.022 |
| roberta | glossed comments only | 520 | 81 | -0.116 | -0.033 | -0.083 | -0.237 | 0.080 |
| llm | all gaming comments | 606 | 294 | -0.015 | -0.053 | 0.038 | -0.004 | 0.081 |
| llm | glossed comments only | 520 | 81 | -0.017 | -0.149 | 0.132 | 0.037 | 0.232 |

gain: F1 with the gloss minus F1 without, on the same comments. did: gain_ingroup minus gain_not_ingroup; a positive did is what the missing-knowledge hypothesis predicts. 'glossed comments only' drops comments with an empty gloss (identical text in both conditions). Paired within a group, independent between groups. 10,000 bootstrap resamples, 95% percentile CIs, items resampled within each community.
