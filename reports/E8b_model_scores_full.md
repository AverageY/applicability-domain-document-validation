> **SUPERSEDED (2026-11-21) — do not quote the `conformal_width` row.** The
> conformal score in this run trained its difficulty model on the main model's
> IN-SAMPLE residuals, which are near-zero overfitting noise, so the score
> failed to rank difficulty even in condition A and appears "at chance in every
> cell". The corrected construction (five-fold out-of-fold residuals, full
> 39-target panel) is `reports/E8b_conformal_oof.json`, and the table reported
> in the manuscript is `reports/E8_metric_method_breadth.md`. The
> `rf_variance` and `lgb_bag_variance` rows of this run are unaffected.

# E8b (full panel): Model-based reliability scores

Targets: 39 of 39 (ABL1, ACHE, AKT1, ALOX5, AURKA, BRAF, BTK, CDK4, CDK9, CHK1, COX2, DPP4, EGFR, ERALPHA, ERK2, FGFR1, FXA, GR, GSK3B, IGF1R, JAK1, JAK2, JAK3, KDR, LCK, MAOA, MAPK14, MET, MTOR, PDE5A, PIK3CA, PIK3CB, PIK3CD, PIM1, ROCK1, SRC, SYK, THROMBIN, TYK2); labels from frozen predictions; RF = 200 trees; LGBM bag = 10 bootstrap fits; conformal = split-conformal with learned difficulty model (q = 0.9).

| score | A | B | C | ΔA→B [CI] |
|---|---|---|---|---|
| ad_max_tanimoto | 0.664 | 0.568 | 0.494 | -0.096 [-0.139, -0.055] |
| rf_variance | 0.721 | 0.585 | 0.576 | -0.136 [-0.169, -0.102] |
| lgb_bag_variance | 0.655 | 0.571 | 0.551 | -0.084 [-0.114, -0.052] |
| conformal_width | 0.516 | 0.507 | 0.505 | -0.009 [-0.026, +0.007] |

**Verdict: PARTIAL (A→B drop holds for variance-based scores — RF tree variance and bagged-LightGBM variance, CIs excluding 0 — but the split-conformal normalized-residual width is at chance in every cell: its learned difficulty model transfers nothing across cells)**

Model-based scores evaluate on the same frozen test predictions as the similarity AD; a negative ΔA→B with CI excluding 0 means the score degrades when documents are held out, like the AD.
