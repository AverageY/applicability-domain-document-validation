# E5b: Range-matched same-doc vs other-doc AD

n = 13411 test compounds, 39 targets, cell A, frozen cells/predictions.

## Premise check (is high similarity almost always same-paper?)

| quantity | value |
|---|---|
| share_sim_same_ge_06 | 0.820 |
| share_sim_other_ge_06 | 0.078 |
| share_sim_same_ge_07 | 0.626 |
| share_sim_other_ge_07 | 0.025 |
| share_same_ge_other | 0.956 |
| median_sim_same | 0.739 |
| median_sim_other | 0.333 |

## AUCs (error > 1 log)

| score | all compounds | common support only |
|---|---|---|
| AD_same | 0.675 | 0.662 (n=11557) |
| AD_other | 0.506 | 0.503 (n=13339) |

Common-support bins (0.05-wide, >= 20 compounds per score): [0.15,0.20), [0.20,0.25), [0.25,0.30), [0.30,0.35), [0.35,0.40), [0.40,0.45), [0.45,0.50), [0.50,0.55), [0.55,0.60), [0.60,0.65), [0.65,0.70), [0.70,0.75), [0.75,0.80), [0.80,0.85)

## Per-bin error rates at matched similarity

| similarity bin | P(err>1 \| same-doc sim in bin) | n | P(err>1 \| other-doc sim in bin) | n |
|---|---|---|---|---|
| [0.15, 0.20) | 0.556 | 45 | 0.182 | 627 |
| [0.20, 0.25) | 0.408 | 152 | 0.142 | 2243 |
| [0.25, 0.30) | 0.367 | 248 | 0.151 | 2528 |
| [0.30, 0.35) | 0.371 | 224 | 0.154 | 1774 |
| [0.35, 0.40) | 0.311 | 196 | 0.169 | 1394 |
| [0.40, 0.45) | 0.314 | 207 | 0.191 | 1325 |
| [0.45, 0.50) | 0.322 | 245 | 0.180 | 968 |
| [0.50, 0.55) | 0.249 | 438 | 0.148 | 866 |
| [0.55, 0.60) | 0.246 | 650 | 0.127 | 592 |
| [0.60, 0.65) | 0.220 | 1009 | 0.119 | 436 |
| [0.65, 0.70) | 0.183 | 1592 | 0.091 | 276 |
| [0.70, 0.75) | 0.133 | 2196 | 0.113 | 186 |
| [0.75, 0.80) | 0.102 | 2586 | 0.125 | 88 |
| [0.80, 0.85) | 0.086 | 1769 | 0.167 | 36 |

Mean gap (other-doc rate − same-doc rate) across common bins: -0.129. **Caution: this table is compositional** — the two columns are different compounds (a compound whose best same-doc neighbour is weak usually has a strong other-doc neighbour, and vice versa), so the gap mixes the scores. The unconfounded tests are below.

## Within same-doc similarity bands: does other-doc similarity rank errors?

| same-doc band | n | AUC of sim_other within band | AUC of sim_same within band |
|---|---|---|---|
| [0.2,0.3) | 400 | 0.519 | 0.498 |
| [0.3,0.4) | 420 | 0.544 | 0.523 |
| [0.4,0.5) | 452 | 0.456 | 0.482 |
| [0.5,0.6) | 1088 | 0.498 | 0.506 |
| [0.6,0.7) | 2601 | 0.455 | 0.537 |
| [0.7,0.8) | 4782 | 0.461 | 0.553 |
| [0.8,0.9) | 2638 | 0.468 | 0.543 |
| [0.9,1.0) | 981 | 0.563 | 0.532 |

Mean within-band AUC of the other-doc score: 0.496 (0.5 = no conditional signal beyond same-doc similarity).

## 2x2 error rates (same-doc / other-doc coverage at 0.6)

| group | n | P(err > 1) |
|---|---|---|
| same_hi_other_hi | 947 | 0.097 |
| same_hi_other_lo | 10055 | 0.125 |
| same_lo_other_hi | 95 | 0.263 |
| same_lo_other_lo | 2314 | 0.308 |

Key cell: same_lo_other_hi vs same_lo_other_lo — among compounds poorly covered by their own paper, does a strong other-paper neighbour reduce error?

## High-similarity other-doc neighbors

Compounds with sim_other >= 0.6: 1042 (7.8% of all); their error rate 0.112 vs 0.159 for the rest; AUC of sim_other within this subset: 0.510; their median sim_same: 0.776.

**Verdict: PASS (document beyond range): even within same-doc similarity bands the other-doc score carries no rank information (mean within-band AUC < 0.55), and on common support AD_other stays at chance while AD_same stays high. The E5 same/other split is not range restriction.**
