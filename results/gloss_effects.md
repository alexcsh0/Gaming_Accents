### What the gloss does to the predictions (900 gaming comments)

| detector | subset | gloss | n | humorous | pred_funny_plain | pred_funny_gloss | precision_plain | precision_gloss | recall_plain | recall_gloss | changed | changed_to_funny | changed_to_not |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| thinc | ingroup | non-empty | 520 | 179 | 0.760 | 0.600 | 0.377 | 0.423 | 0.832 | 0.737 | 171 | 44 | 127 |
| thinc | ingroup | empty (same text) | 86 | 31 | 0.674 | 0.674 | 0.379 | 0.379 | 0.710 | 0.710 | 0 | 0 | 0 |
| thinc | not ingroup | non-empty | 81 | 26 | 0.704 | 0.753 | 0.333 | 0.377 | 0.731 | 0.885 | 22 | 13 | 9 |
| thinc | not ingroup | empty (same text) | 213 | 82 | 0.596 | 0.596 | 0.402 | 0.402 | 0.622 | 0.622 | 0 | 0 | 0 |
| roberta | ingroup | non-empty | 520 | 179 | 0.429 | 0.281 | 0.448 | 0.425 | 0.559 | 0.346 | 151 | 37 | 114 |
| roberta | ingroup | empty (same text) | 86 | 31 | 0.267 | 0.267 | 0.609 | 0.609 | 0.452 | 0.452 | 0 | 0 | 0 |
| roberta | not ingroup | non-empty | 81 | 26 | 0.383 | 0.321 | 0.419 | 0.423 | 0.500 | 0.423 | 15 | 5 | 10 |
| roberta | not ingroup | empty (same text) | 213 | 82 | 0.315 | 0.315 | 0.537 | 0.537 | 0.439 | 0.439 | 0 | 0 | 0 |
| llm | ingroup | non-empty | 520 | 179 | 0.544 | 0.667 | 0.498 | 0.450 | 0.788 | 0.872 | 108 | 86 | 22 |
| llm | ingroup | empty (same text) | 86 | 31 | 0.535 | 0.535 | 0.500 | 0.500 | 0.742 | 0.742 | 0 | 0 | 0 |
| llm | not ingroup | non-empty | 81 | 26 | 0.519 | 0.654 | 0.571 | 0.415 | 0.923 | 0.846 | 17 | 14 | 3 |
| llm | not ingroup | empty (same text) | 213 | 82 | 0.451 | 0.451 | 0.625 | 0.615 | 0.732 | 0.720 | 4 | 2 | 2 |

pred_funny: share of comments predicted funny. Comments with an empty gloss were sent with identical text in both conditions, so changes there are run-to-run noise (only the zero-shot LLM is not deterministic).
