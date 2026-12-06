### THInC on the HaHackathon test set

| model | ensemble_f1 | precision | recall | incongruity_f1 | surprise_f1 | superiority_f1 | relief_f1 |
|---|---|---|---|---|---|---|---|
| Normalised text | 0.845 | 0.827 | 0.863 | 0.802 | 0.773 | 0.774 | 0.836 |
| Original format | 0.848 | 0.828 | 0.868 | 0.792 | 0.779 | 0.784 | 0.831 |

HaHackathon test set (n = 1000), threshold 0.5. The THInC paper reports an ensemble F1 of 0.851. Feasibility check: passed on 20 gaming comments, with 164 feature columns (42 incongruity, 30 surprise, 25 superiority, 46 relief), Llama-2 features skipped.
