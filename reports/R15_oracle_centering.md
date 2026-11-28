# R15. Oracle within-publication centering

| cell | targets | AD AUC raw | AD AUC centered | R2 raw | R2 centered |
|---|---|---|---|---|---|
| unseen_same | 39 | 0.565 | 0.536 | -0.284 | -0.136 |
| unseen_future | 39 | 0.483 | 0.507 | -0.455 | -0.122 |

## R2 on the target's test-set mean, the baseline of the raw column

R2 centered above uses each publication's own mean as the baseline, so it cannot be compared with R2 raw. The columns below can.

| cell | R2 raw | R2 offset-corrected, mean | median | targets >= 0 | R2 of publication means alone |
|---|---|---|---|---|---|
| unseen_same | -0.284 | 0.399 | 0.511 | 36 of 39 | 0.483 |
| unseen_future | -0.455 | 0.530 | 0.596 | 38 of 39 | 0.573 |

## R2 centered (each publication's own mean as the baseline), by target

| cell | mean | median | targets above 0 | two lowest (publications) | mean without them |
|---|---|---|---|---|---|
| unseen_same | -0.136 | 0.019 | 23 of 39 | PIK3CD -3.30 (5), CDK9 -1.88 (1) | -0.004 |
| unseen_future | -0.122 | -0.065 | 13 of 39 | LCK -0.92 (6), CHK1 -0.69 (7) | -0.086 |

## Condition A treated the same way, and paired drops from A (same filtered molecules)

Condition A, AD AUC: offsets kept 0.646, removed 0.610.

| step | offsets kept | offsets removed |
|---|---|---|
| A to B | +0.081 [+0.031, +0.135] | +0.074 [+0.033, +0.114] |
| A to C | +0.164 [+0.118, +0.213] | +0.103 [+0.060, +0.143] |
