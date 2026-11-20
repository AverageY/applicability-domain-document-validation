# R12: Table 1 model rows, reproduced offline

equal-weight-per-target AD AUC for flagging >1-log errors; sim from the frozen panel_ad_lgbm_* files, err recomputed from each model's own frozen predictions.

Intervals: target-level percentile bootstrap, 2000 draws, seed 42. Premises checked: max |err − |pred−obs|| = 0.0e+00, misaligned prediction files = 0.

| model | A: publications seen | B: publications withheld | C: future publications |
|---|---|---|---|
| LightGBM | 0.664 [0.639, 0.689] | 0.568 [0.527, 0.611] | 0.494 [0.461, 0.525] |
| Random forest | 0.674 [0.649, 0.697] | 0.562 [0.519, 0.603] | 0.521 [0.487, 0.552] |
| Graph neural network | 0.613 [0.582, 0.644] | 0.564 [0.527, 0.603] | 0.520 [0.486, 0.555] |

Per-target A→B change for the primary model: 27 of 39 targets decline, 12 improve; mean +0.096, median +0.090.

Targets where the AD improves under publication holdout: CDK4, DPP4, ERK2, FXA, JAK1, JAK2, LCK, MAPK14, PIK3CD, ROCK1, SRC, TYK2.
