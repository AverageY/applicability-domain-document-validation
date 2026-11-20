# E11: Neighbor-stratified AD performance (A vs B vs C) — SUPERSEDED BY E11b

> E11b (`E11b_fine_bins.md`) refines this analysis with 0.1-wide neighbor-similarity bins and document-clustered CIs. The refined conclusion (pre-set wording): **close other-paper neighbours only PARTIALLY substitute** — closeness helps strongly within each cell, and a residual A-advantage persists at matched fine-bin closeness, but cross-set composition and inter-paper label noise (Landrum & Riniker 2024) prevent attributing that residual to provenance alone. Read E11b; this report is kept for the coarse numbers.

# E11: Neighbor-stratified AD performance (A vs B vs C)

Test compounds split by whether they have a close training neighbour (max Tanimoto >= threshold). A-Hi neighbours are same-paper; B/C-Hi neighbours are other-paper (test papers are held out). All numbers pooled over the 39 frozen targets; labels err > 1 log.

## Threshold >= 0.7

| cell / group | n | error rate | MAE | within-group AUC (pooled) |
|---|---|---|---|---|
| A-hi | 8285 | 0.098 | 0.450 | 0.581 |
| A-lo | 5126 | 0.248 | 0.702 | 0.604 |
| B-hi | 1183 | 0.208 | 0.625 | 0.498 |
| B-lo | 12912 | 0.383 | 0.991 | 0.513 |
| C-hi | 996 | 0.277 | 0.809 | 0.568 |
| C-lo | 21393 | 0.406 | 0.947 | 0.520 |


## Threshold >= 0.6

| cell / group | n | error rate | MAE | within-group AUC (pooled) |
|---|---|---|---|---|
| A-hi | 10979 | 0.123 | 0.491 | 0.628 |
| A-lo | 2432 | 0.303 | 0.796 | 0.587 |
| B-hi | 3198 | 0.243 | 0.711 | 0.554 |
| B-lo | 10897 | 0.406 | 1.033 | 0.462 |
| C-hi | 2795 | 0.341 | 0.902 | 0.563 |
| C-lo | 19594 | 0.409 | 0.947 | 0.518 |

**Verdict: PROVENANCE-MATTERS — even with a close (>= 0.7) other-paper neighbour, B-Hi compounds keep high error (0.208 vs A-Hi 0.098) and the within-group AUC stays at 0.498. Same-paper provenance matters beyond similarity; the thesis strengthens.**

Pre-set rules: closeness-operative = B-Hi error within 0.05 of A-Hi AND within-group AUC >= 0.60; provenance-matters = B-Hi error >= A-Hi + 0.10 OR within-group AUC < 0.55; else mixed.

## Honest reading

1. **The reviewer's decisive comparison**: B-Hi (close OTHER-paper neighbour) has within-group AD AUC **0.498 — chance** — versus A-Hi 0.581, and an error rate **0.208 — more than double A-Hi's 0.098**. A close other-paper neighbour does not restore either the model's accuracy or the AD's ranking skill. Per the pre-set rule, provenance matters beyond similarity.
2. **But closeness is not nothing**: within cell B itself, compounds WITH a ≥ 0.7 other-paper neighbour have roughly half the error rate of those without (0.208 vs 0.383). Close other-paper analogues partially support the model; they just fall far short of same-paper analogues. C shows the same partial pattern (0.277 vs 0.406).
3. **Mechanistic detail worth keeping**: in cell A the within-group AUCs (0.581 Hi / 0.604 Lo) show the AD ranks poorly WITHIN each regime — its 0.664 pooled AUC comes mostly from the BETWEEN-regime separation (error 0.098 with a close same-paper neighbour vs 0.248 without). The AD is, to first order, a detector of "does this compound have a close same-paper neighbour" — which is exactly why it collapses when that regime disappears.
4. **Caveat**: A-Hi and B-Hi are drawn from different test sets (scaffold-split vs document-holdout), and B-Hi compounds (8% of B) are the rare cross-paper analogues — plausibly a chemically distinct subset (series deliberately measured across papers). The within-B Hi/Lo contrast (0.208 vs 0.383) is internal and clean; the A-Hi/B-Hi gap carries this cross-set caveat.
