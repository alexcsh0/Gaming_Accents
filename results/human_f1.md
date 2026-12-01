### Human agreement as F1, next to the detectors (250 shared items)

| community | n | humorous | human_pair_f1_mean | human_pair_f1_min | human_pair_f1_max | thinc_f1 | roberta_f1 | llm_f1 |
|---|---|---|---|---|---|---|---|---|
| jokes | 50 | 24 | 0.640 | 0.571 | 0.741 | 0.656 | 0.667 | 0.769 |
| funny | 50 | 28 | 0.713 | 0.653 | 0.818 | 0.714 | 0.667 | 0.800 |
| leagueoflegends | 50 | 18 | 0.682 | 0.611 | 0.810 | 0.500 | 0.789 | 0.744 |
| dota2 | 50 | 17 | 0.407 | 0.370 | 0.462 | 0.408 | 0.312 | 0.625 |
| tf2 | 50 | 14 | 0.537 | 0.513 | 0.579 | 0.426 | 0.276 | 0.667 |
| gaming_pooled | 150 | 49 | 0.547 | 0.512 | 0.581 | 0.446 | 0.485 | 0.677 |

human_pair_f1: F1 on the humorous class between two annotators, for each of the three pairs (symmetric, so no annotator is treated as gold). Detector columns: F1 against the majority label on the same items. 50 items per community; read the pooled row first.
