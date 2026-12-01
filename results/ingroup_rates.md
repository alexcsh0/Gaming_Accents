### In-group vs non-in-group gaming comments, by half

| detector | half | ingroup | n | humorous | f1 | all_joke_f1 | mcc | tpr | fpr | auc |
|---|---|---|---|---|---|---|---|---|---|---|
| thinc | all | 1 | 606 | 210 | 0.516 | 0.515 | 0.112 | 0.814 | 0.712 | 0.605 |
| thinc | all | 0 | 294 | 108 | 0.479 | 0.537 | 0.035 | 0.648 | 0.613 | 0.558 |
| thinc | random | 1 | 298 | 79 | 0.416 | 0.419 | 0.072 | 0.772 | 0.699 | 0.614 |
| thinc | random | 0 | 152 | 33 | 0.323 | 0.357 | 0.008 | 0.606 | 0.597 | 0.576 |
| thinc | prescreened | 1 | 308 | 131 | 0.595 | 0.597 | 0.131 | 0.840 | 0.729 | 0.590 |
| thinc | prescreened | 0 | 142 | 75 | 0.595 | 0.691 | 0.026 | 0.667 | 0.642 | 0.538 |
| roberta | all | 1 | 606 | 210 | 0.500 | 0.515 | 0.203 | 0.543 | 0.333 | 0.630 |
| roberta | all | 0 | 294 | 108 | 0.476 | 0.537 | 0.195 | 0.454 | 0.263 | 0.620 |
| roberta | random | 1 | 298 | 79 | 0.415 | 0.419 | 0.159 | 0.494 | 0.320 | 0.627 |
| roberta | random | 0 | 152 | 33 | 0.459 | 0.357 | 0.291 | 0.515 | 0.202 | 0.672 |
| roberta | prescreened | 1 | 308 | 131 | 0.560 | 0.597 | 0.221 | 0.573 | 0.350 | 0.622 |
| roberta | prescreened | 0 | 142 | 75 | 0.485 | 0.691 | 0.055 | 0.427 | 0.373 | 0.566 |
| llm | all | 1 | 606 | 210 | 0.609 | 0.515 | 0.348 | 0.781 | 0.417 | n/a |
| llm | all | 0 | 294 | 108 | 0.683 | 0.537 | 0.471 | 0.778 | 0.290 | n/a |
| llm | random | 1 | 298 | 79 | 0.615 | 0.419 | 0.455 | 0.797 | 0.288 | n/a |
| llm | random | 0 | 152 | 33 | 0.541 | 0.357 | 0.399 | 0.606 | 0.176 | n/a |
| llm | prescreened | 1 | 308 | 131 | 0.605 | 0.597 | 0.203 | 0.771 | 0.576 | n/a |
| llm | prescreened | 0 | 142 | 75 | 0.744 | 0.691 | 0.387 | 0.853 | 0.493 | n/a |

Plain text. half: all gaming comments, or only the random or pre-screened half. all_joke_f1: F1 of calling every comment a joke.
