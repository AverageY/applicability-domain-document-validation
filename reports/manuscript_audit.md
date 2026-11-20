# Manuscript audit (recomputed from frozen artifacts)

## A1. Table 2 / Table 1 consistency

Recomputed pooled AUCs (should match Table 1):

| cell | equal-target | n-weighted | compound-pooled |
|---|---|---|---|
| seen_same | 0.664 | 0.668 | 0.677 |
| unseen_same | 0.568 | 0.570 | 0.540 |
| unseen_future | 0.494 | 0.526 | 0.530 |

Recomputed deltas (difference-of-pooled definition; steps sum to total; positive = A higher than the comparison cell):

| contrast | equal-target | n-weighted | compound-pooled |
|---|---|---|---|
| A->B | +0.096 [+0.055, +0.139] | +0.098 [+0.037, +0.160] | +0.137 |
| B->C | +0.074 [+0.019, +0.128] | +0.044 [-0.021, +0.109] | +0.010 |
| A->C | +0.169 [+0.131, +0.212] | +0.142 [+0.106, +0.181] | +0.147 |

n-weighted steps: A−B = +0.098, B−C = +0.044, A−C = +0.142 (sum matches: True).

**'71% loss' is wrong.** Correct figures: the n-weighted future cell loses 85% of the above-chance margin (A→C); equal-target 103% (A 0.664 → C 0.494). Proposed text: 'the future cell retains 15% of the seen-document above-chance margin under n-weighted pooling (0.526 vs 0.668; a 85% loss)'.

## A2. Compound-pooled CIs (E7a document-clustered bootstrap)

| statistic | mean [95% CI] |
|---|---|
| Δ A→B (compound-pooled) | -0.138 [-0.221, -0.063] |
| Δ A→C (compound-pooled) | -0.145 [-0.181, -0.108] |

Both compound-pooled deltas exclude zero — the claim 'excludes zero in every weighting scheme' is now backed by document-clustered CIs.

## A3. Target-count reconciliation

- **panel_table1: 39 targets**
- **cut_sensitivity_2020: 37 targets** (skipped: {"AKT1": "unseen_same test too small", "ROCK1": "unseen_same test too small"})
- **cluster_vs_doc: 37 targets** (skipped: {"ABL1": "cell not viable", "ERALPHA": "cell not viable"})
- **decomposition_table5: 21 targets**
- **ad_mechanism_table3: 39 targets**

The two '37's are DIFFERENT subsets: cut sensitivity excludes AKT1 and ROCK1 (unseen-same test too small); the cluster experiment excludes ABL1 and ERALPHA (cluster cell not viable). Each table caption must state its own eligibility rule; do not label both '37 targets' as if identical.

## A4. Table 5 recomputation (21 targets, between-document share)

between_share = between-document MSE / total MSE of test errors (test documents with ≥10 compounds, ≥5 docs/cell). Δ = share(high cell) − share(low cell)? NO — the manuscript's convention is share(A) − share(B): **negative = the between-document share of error FALLS when documents are held out**. Add this definition to Methods.

| contrast | mean | n negative | bootstrap CI | fixed-effect CI | random-effects CI |
|---|---|---|---|---|---|
| A->B | -0.267 | 19/21 | [-0.365, -0.167] | [-0.340, -0.202] | [-0.354, -0.178] |
| B->C | -0.072 | 13/21 | [-0.167, +0.026] | [-0.146, -0.002] | [-0.176, +0.030] |
| A->C | -0.339 | 18/21 | [-0.445, -0.222] | [-0.453, -0.348] | [-0.467, -0.281] |

The manuscript's A→B CI [−0.377, −0.162] matches NONE of the three recomputed intervals (bootstrap / fixed / random-effects) — it appears to come from a stale artifact. Replace with one of the recomputed intervals (recommend random-effects given heterogeneity I² ≈ 36%).

## A5. Coverage and RMSE inside/outside the 0.35 domain (promised §2.6)

| cell | coverage (sim ≥ 0.35) | RMSE inside | RMSE outside | n in / out |
|---|---|---|---|---|
| seen_same | 0.957 | 0.710 | 1.303 | 12837 / 574 |
| unseen_same | 0.690 | 1.284 | 1.270 | 9728 / 4367 |
| unseen_future | 0.623 | 1.171 | 1.195 | 13955 / 8434 |

## A6. A→B delta per error threshold

| threshold | n | A | B | Δ A→B [CI] |
|---|---|---|---|---|
| 0.5 log | 39 | 0.617 | 0.562 | +0.056 [+0.017, +0.096] |
| 1.0 log | 39 | 0.664 | 0.568 | +0.096 [+0.053, +0.138] |
| 1.5 log | 35 | 0.708 | 0.575 | +0.134 [+0.075, +0.196] |

## A7. 'Clusters explain none' vs '~10%'

cluster_vs_doc.json: Δ S−A = +0.009 [-0.024, +0.040]; Δ B−A = -0.090 [-0.132, -0.046].

The point ratio |Δ S−A| / |Δ B−A| ≈ 10% has the WRONG SIGN for 'clusters explain 10% of the degradation' — S is slightly ABOVE A, so cluster holdout costs nothing (point estimate is a small gain; CI includes zero). §3.3's 'approximately 10%' must be replaced with 'none detectable' (point estimate +0.009, CI includes zero), matching the abstract and the plain-language summary.
