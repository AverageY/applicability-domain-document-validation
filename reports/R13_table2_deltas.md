# R13: Table 2, assembled with interval units labelled

Table 2: change in equal-weight / size-weighted / compound-pooled AD AUC between conditions, positive meaning condition A is higher.

5 of 9 cells carry a publication-level interval (the more conservative unit, marked * in Table 2); 4 carry a target-level interval (marked †). Sources: `reports/manuscript_audit.json` for every point estimate and the target-level intervals, `reports/E7a_dBC.json` for the publication-level intervals (stored there as B−A, negated here).

| what is removed | equal weight | weight by size | all molecules pooled |
|---|---|---|---|
| Publications only (A→B) | +0.096 [+0.063, +0.138]* | +0.098 [+0.037, +0.160]† | +0.137 [+0.063, +0.221]* |
| Time on top of publications (B→C) | +0.074 [+0.019, +0.128]† | +0.044 [-0.021, +0.109]† | +0.010 [-0.076, +0.081]* |
| Both (A→C) | +0.169 [+0.123, +0.192]* | +0.142 [+0.106, +0.181]† | +0.147 [+0.108, +0.181]* |

\* resamples publications; † resamples targets.

Note: a publication-level interval is not centred on the point estimate it accompanies, because the point estimate is the pooled difference while the interval comes from a bootstrap whose mean differs slightly. The largest such gap in this table is 0.013.
