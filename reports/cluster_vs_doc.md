# Chemical-cluster vs. document holdout

n = 37 targets (Butina clusters, ECFP4, Tanimoto cutoff 0.4)

| cell | pooled AUC |
|---|---|
| A | 0.666 |
| S | 0.675 |
| B | 0.575 |

Δ S−A (cluster-only): +0.009 [-0.023556963932525394, 0.04044454242140219]
Δ B−A (document-only): -0.090 [-0.13231476295063793, -0.045957627320430655]
Δ B−S (document beyond cluster): -0.099 [-0.1495274214504595, -0.0461025547169341]

Fraction of A→B collapse explained by chemical clusters: 10%
Targets where cluster holdout explains ≥80% of the doc effect: 16/37

**Interpretation: chemical-cluster holdout explains little of the A→B degradation.**
The 'document effect' is substantially beyond chemical-series identity: something
about publication provenance (assay context, potency range, lab-specific protocols)
carries information that chemical clustering does not capture.
