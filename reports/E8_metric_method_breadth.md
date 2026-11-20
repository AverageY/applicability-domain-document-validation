# E8: Metric and method breadth (manuscript Figure 4 and Table S4)

Six similarity-based AD metrics and three model-based reliability scores, all on the full 39-target panel, equal-target-mean AUC for detecting >1-log errors. Similarity rows are point estimates (the primary metric's intervals are in Table 1 and Table S3). The three model-based rows carry 95% percentile bootstrap intervals over targets (10,000 draws).

The conformal row uses the corrected construction: its difficulty model is trained on five-fold OUT-OF-FOLD residuals (`5-fold OOF residuals for sigma-hat; q=0.9; all else as E8b_full`). The in-sample-residual version in `E8b_model_scores_full.json` is superseded and must not be quoted.

All three model-based scores are evaluated against the primary LightGBM model's errors, as is the similarity AD, so the rows are directly comparable; a score's ability to rank its own model's errors is not measured here.

| score | A | B | C | drop A→B |
|---|---|---|---|---|
| Max-Tanimoto ECFP4 (primary) | 0.664 | 0.568 | 0.494 | +0.096 |
| kNN-5 mean ECFP4 | 0.666 | 0.574 | 0.499 | +0.091 |
| kNN-10 mean ECFP4 | 0.658 | 0.577 | 0.502 | +0.082 |
| Max-Tanimoto ECFP6 | 0.667 | 0.566 | 0.497 | +0.101 |
| Max-Tanimoto MACCS | 0.633 | 0.570 | 0.509 | +0.063 |
| Neighbour count > 0.4 | 0.630 | 0.579 | 0.504 | +0.052 |
| Random-forest tree variance | 0.721 [0.697, 0.745] | 0.585 [0.554, 0.619] | 0.576 [0.547, 0.609] | +0.136 |
| Bagged-LightGBM variance | 0.655 [0.630, 0.681] | 0.571 [0.549, 0.595] | 0.551 [0.520, 0.586] | +0.084 |
| Split-conformal width (OOF) | 0.645 [0.620, 0.671] | 0.554 [0.524, 0.583] | 0.562 [0.529, 0.597] | +0.092 |

All six similarity metrics degrade from A to B and from A to C; the A→B drop ranges from +0.052 to +0.101. The three model-based scores degrade too, by +0.084 to +0.136, with every interval excluding zero.

**Verdict: PASS — the A→B drop is not specific to one AD definition or to similarity-based scoring. On future publications the three model-based scores retain a modest margin (0.551–0.576) where the similarity AD reaches chance (0.494).**
