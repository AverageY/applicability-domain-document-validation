# E6: Noise-floor / label-noise control

(a) inter-document noise from 39 targets; (c) 5 offset replicates per target.

## (a) Inter-document pIC50 noise (SD across per-document means)

| target | sigma | sigma (median) | n multi-doc compounds |
|---|---|---|---|
| ABL1 | 0.166 | 0.000 | 156 |
| ACHE | 0.461 | 0.002 | 212 |
| AKT1 | 0.215 | 0.000 | 39 |
| ALOX5 | 0.622 | 0.330 | 27 |
| AURKA | 0.341 | 0.000 | 52 |
| BRAF | 0.292 | 0.000 | 47 |
| BTK | 0.228 | 0.000 | 1691 |
| CDK4 | 0.224 | 0.000 | 127 |
| CDK9 | 0.327 | 0.000 | 91 |
| CHK1 | 0.233 | 0.002 | 28 |
| COX2 | 0.546 | 0.127 | 103 |
| DPP4 | 0.356 | 0.000 | 135 |
| EGFR | 0.408 | 0.000 | 550 |
| ERALPHA | 0.473 | 0.198 | 46 |
| ERK2 | 0.282 | 0.000 | 1144 |
| FGFR1 | 0.162 | 0.000 | 576 |
| FXA | 0.447 | 0.077 | 63 |
| GR | 0.235 | 0.000 | 30 |
| GSK3B | 0.403 | 0.001 | 137 |
| IGF1R | 0.167 | 0.021 | 22 |
| JAK1 | 0.289 | 0.000 | 715 |
| JAK2 | 0.583 | 0.000 | 761 |
| JAK3 | 0.268 | 0.000 | 838 |
| KDR | 0.326 | 0.000 | 447 |
| LCK | 0.333 | 0.000 | 34 |
| MAOA | 0.504 | 0.110 | 65 |
| MAPK14 | 0.262 | 0.000 | 230 |
| MET | 0.249 | 0.000 | 152 |
| MTOR | 0.389 | 0.000 | 81 |
| PDE5A | 0.533 | 0.000 | 52 |
| PIK3CA | 0.142 | 0.000 | 494 |
| PIK3CB | 0.295 | 0.000 | 282 |
| PIK3CD | 0.221 | 0.038 | 417 |
| PIM1 | 0.410 | 0.000 | 45 |
| ROCK1 | 0.238 | 0.000 | 75 |
| SRC | 0.274 | 0.003 | 121 |
| SYK | 0.164 | 0.000 | 374 |
| THROMBIN | 0.304 | 0.002 | 46 |
| TYK2 | 0.236 | 0.000 | 624 |

## (b) AD AUC with noise-scaled error thresholds (pooled, equal-target)

| threshold | A | B | C |
|---|---|---|---|
| err > 1 log (raw) | 0.664 | 0.568 | 0.494 |
| err > 2 sigma_noise | 0.625 | 0.568 | 0.512 |
| err > 1 sigma_noise | 0.601 | 0.560 | 0.526 |

## (b) Cross-document median labels (cell A subsets)

| target | n | AUC (cross-doc label) | prev |
|---|---|---|---|
| BTK | 118 | 0.642 | 0.161 |
| EGFR | 48 | 0.802 | 0.188 |
| ERK2 | 44 | 0.590 | 0.318 |
| JAK1 | 81 | 0.779 | 0.099 |
| JAK2 | 49 | 0.490 | 0.388 |
| JAK3 | 52 | 0.879 | 0.192 |
| KDR | 39 | 0.706 | 0.128 |
| MAPK14 | 50 | 0.673 | 0.100 |
| PIK3CA | 102 | 0.562 | 0.049 |

## (c) Document-offset simulation (cell A, pooled)

| statistic | value |
|---|---|
| raw_A | 0.664 |
| raw_B | 0.568 |
| auc_pert | 0.671 |
| auc_true | 0.640 |
| auc_same_pert | 0.673 |
| auc_other_pert | 0.524 |
| prev_pert | — |

**Interpretation: SUFFICIENT — document-level offsets at the measured inter-document noise SD could produce the full cell-A AD signal (0.671 vs raw 0.664, and ~70% of the same/other split). This is a sufficiency result only: E6b's cross-document-label analysis (BTK 0.642, EGFR 0.802, JAK3 0.879) indicates the signal is not purely a label-noise artifact, so noise is not established as necessary. The necessity side is tested directly in E6d (document-centered labels).**

Same-doc minus other-doc AUC under perturbation: +0.149 (positive = offsets generate a same-document AD signal).
