### ROC AUC of each theory classifier

| testset | theory | auc | ci_low | ci_high |
|---|---|---|---|---|
| hahackathon | incongruity | 0.805 | 0.776 | 0.831 |
| hahackathon | surprise | 0.785 | 0.757 | 0.812 |
| hahackathon | superiority | 0.771 | 0.741 | 0.800 |
| hahackathon | relief | 0.845 | 0.819 | 0.869 |
| hahackathon | ensemble | 0.869 | 0.846 | 0.891 |
| leagueoflegends | incongruity | 0.538 | 0.470 | 0.605 |
| leagueoflegends | surprise | 0.581 | 0.512 | 0.650 |
| leagueoflegends | superiority | 0.625 | 0.559 | 0.690 |
| leagueoflegends | relief | 0.538 | 0.469 | 0.605 |
| leagueoflegends | ensemble | 0.562 | 0.493 | 0.630 |
| dota2 | incongruity | 0.529 | 0.462 | 0.596 |
| dota2 | surprise | 0.555 | 0.486 | 0.625 |
| dota2 | superiority | 0.570 | 0.502 | 0.636 |
| dota2 | relief | 0.555 | 0.489 | 0.622 |
| dota2 | ensemble | 0.558 | 0.491 | 0.626 |
| tf2 | incongruity | 0.614 | 0.541 | 0.683 |
| tf2 | surprise | 0.615 | 0.545 | 0.681 |
| tf2 | superiority | 0.662 | 0.592 | 0.728 |
| tf2 | relief | 0.622 | 0.552 | 0.690 |
| tf2 | ensemble | 0.651 | 0.580 | 0.719 |
| funny | incongruity | 0.536 | 0.469 | 0.603 |
| funny | surprise | 0.576 | 0.509 | 0.641 |
| funny | superiority | 0.650 | 0.585 | 0.712 |
| funny | relief | 0.542 | 0.477 | 0.608 |
| funny | ensemble | 0.562 | 0.496 | 0.627 |
| jokes | incongruity | 0.514 | 0.447 | 0.579 |
| jokes | surprise | 0.589 | 0.524 | 0.651 |
| jokes | superiority | 0.584 | 0.520 | 0.648 |
| jokes | relief | 0.599 | 0.534 | 0.663 |
| jokes | ensemble | 0.583 | 0.518 | 0.647 |
| gaming_pooled | incongruity | 0.559 | 0.519 | 0.598 |
| gaming_pooled | surprise | 0.582 | 0.542 | 0.621 |
| gaming_pooled | superiority | 0.619 | 0.581 | 0.657 |
| gaming_pooled | relief | 0.569 | 0.529 | 0.607 |
| gaming_pooled | ensemble | 0.589 | 0.550 | 0.627 |
| gaming_random | incongruity | 0.579 | 0.521 | 0.638 |
| gaming_random | surprise | 0.605 | 0.541 | 0.668 |
| gaming_random | superiority | 0.623 | 0.560 | 0.686 |
| gaming_random | relief | 0.586 | 0.522 | 0.650 |
| gaming_random | ensemble | 0.604 | 0.542 | 0.667 |

10,000 bootstrap resamples, 95% percentile CIs; theory scores thresholded at 0.5; plain condition. AUC uses the probability score, so it does not depend on the threshold or the base rate; 0.5 is chance.
