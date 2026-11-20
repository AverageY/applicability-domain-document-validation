> **SUPERSEDED (2026-11-21) — do not quote the `conformal_width` row.** The
> conformal score in this run trained its difficulty model on the main model's
> IN-SAMPLE residuals, which are near-zero overfitting noise, so the score
> failed to rank difficulty even in condition A and appears "at chance in every
> cell". The corrected construction (five-fold out-of-fold residuals, full
> 39-target panel) is `reports/E8b_conformal_oof.json`, and the table reported
> in the manuscript is `reports/E8_metric_method_breadth.md`. The
> `rf_variance` and `lgb_bag_variance` rows of this run are unaffected.

# E8b: Model-based reliability scores

Targets: BTK, EGFR, PIK3CA, JAK3, SYK, MAPK14; labels from frozen predictions; RF = 200 trees; LGBM bag = 10 bootstrap fits; conformal = split-conformal with learned difficulty model (q = 0.9).

| score | A | B | C | ΔA→B [CI] |
|---|---|---|---|---|
| ad_max_tanimoto | 0.709 | 0.538 | 0.546 | -0.172 [-0.292, -0.066] |
| rf_variance | 0.778 | 0.595 | 0.588 | -0.183 [-0.279, -0.102] |
| lgb_bag_variance | 0.681 | 0.560 | 0.560 | -0.121 [-0.150, -0.091] |
| conformal_width | 0.500 | 0.507 | 0.505 | +0.007 [-0.027, +0.030] |

**Verdict: PARTIAL — the A→B drop holds for the variance-based scores (RF tree variance −0.183 [−0.279, −0.102]; bagged-LightGBM variance −0.121 [−0.150, −0.091]; both CIs exclude 0), but the split-conformal normalized-residual width is at chance in every cell (0.500/0.507/0.505) — its learned difficulty model transfers nothing across cells.**

Model-based scores evaluate on the same frozen test predictions as the similarity AD; a negative ΔA→B with CI excluding 0 means the score degrades when documents are held out, like the AD.
