# E5b: Range-matched same-doc vs other-doc AD

n = 3122 test compounds, 6 targets, cell A, frozen cells/predictions.

## Premise check (is high similarity almost always same-paper?)

| quantity | value |
|---|---|
| share_sim_same_ge_06 | 0.862 |
| share_sim_other_ge_06 | 0.086 |
| share_sim_same_ge_07 | 0.675 |
| share_sim_other_ge_07 | 0.030 |
| share_same_ge_other | 0.970 |
| median_sim_same | 0.754 |
| median_sim_other | 0.354 |

## AUCs (error > 1 log)

| score | all compounds | common support only |
|---|---|---|
| AD_same | 0.716 | 0.671 (n=2093) |
| AD_other | 0.488 | 0.491 (n=2641) |

Common-support bins (0.05-wide, >= 20 compounds per score): [0.25,0.30), [0.30,0.35), [0.35,0.40), [0.40,0.45), [0.45,0.50), [0.50,0.55), [0.55,0.60), [0.60,0.65), [0.65,0.70), [0.70,0.75), [0.75,0.80)

## Per-bin error rates at matched similarity

| similarity bin | P(err>1 \| same-doc sim in bin) | n | P(err>1 \| other-doc sim in bin) | n |
|---|---|---|---|---|
| [0.25, 0.30) | 0.578 | 45 | 0.156 | 546 |
| [0.30, 0.35) | 0.417 | 48 | 0.147 | 511 |
| [0.35, 0.40) | 0.407 | 27 | 0.167 | 389 |
| [0.40, 0.45) | 0.345 | 29 | 0.156 | 353 |
| [0.45, 0.50) | 0.312 | 48 | 0.197 | 228 |
| [0.50, 0.55) | 0.288 | 73 | 0.220 | 214 |
| [0.55, 0.60) | 0.297 | 138 | 0.144 | 146 |
| [0.60, 0.65) | 0.288 | 215 | 0.127 | 118 |
| [0.65, 0.70) | 0.209 | 368 | 0.088 | 57 |
| [0.70, 0.75) | 0.125 | 496 | 0.137 | 51 |
| [0.75, 0.80) | 0.116 | 606 | 0.107 | 28 |

Mean gap (other-doc rate − same-doc rate) across common bins: -0.158. **Caution: this table is compositional** — the two columns are different compounds (a compound whose best same-doc neighbour is weak usually has a strong other-doc neighbour, and vice versa), so the gap mixes the scores. The unconfounded tests are below.

## Within same-doc similarity bands: does other-doc similarity rank errors?

| same-doc band | n | AUC of sim_other within band | AUC of sim_same within band |
|---|---|---|---|
| [0.2,0.3) | 60 | 0.661 | 0.410 |
| [0.3,0.4) | 75 | 0.541 | 0.484 |
| [0.4,0.5) | 77 | 0.468 | 0.511 |
| [0.5,0.6) | 211 | 0.480 | 0.518 |
| [0.6,0.7) | 583 | 0.459 | 0.575 |
| [0.7,0.8) | 1102 | 0.416 | 0.550 |
| [0.8,0.9) | 729 | 0.436 | 0.591 |
| [0.9,1.0) | 276 | 0.413 | 0.651 |

Mean within-band AUC of the other-doc score: 0.484 (0.5 = no conditional signal beyond same-doc similarity).

## High-similarity other-doc neighbors

Compounds with sim_other >= 0.6: 270 (8.6% of all); their error rate 0.115 vs 0.161 for the rest; AUC of sim_other within this subset: 0.547; their median sim_same: 0.786.

**Verdict: PASS (not range restriction): even within same-doc similarity bands the other-doc score carries no rank information (mean within-band AUC < 0.55), and on common support AD_other stays at chance while AD_same stays high. The E5 same/other split is not range restriction.**
