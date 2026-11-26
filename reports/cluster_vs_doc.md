# Chemical-cluster vs. document holdout

n = 39 targets (Butina clusters, ECFP4, Tanimoto cutoff 0.4)

| cell | pooled AUC |
|---|---|
| A | 0.664 |
| S | 0.610 |
| B | 0.567 |

Δ S−A (cluster-only): -0.054 [-0.08792957817664522, -0.020573712421558168]
Δ B−A (document-only): -0.097 [-0.1417709454273486, -0.052780513681300247]
Δ B−S (document beyond cluster): -0.043 [-0.08777631418950542, 0.0029156324076663256]

Fraction of A→B collapse explained by chemical clusters: 56%
Targets where cluster holdout explains ≥80% of the doc effect: 18/39

**Interpretation: both chemical-series and document-level information contribute.**
Chemical clusters explain approximately 56% of the A→B degradation;
the remainder is document-associated information beyond chemical-series structure.
