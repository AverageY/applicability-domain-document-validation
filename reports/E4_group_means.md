# E4: Group-mean controls — which grouping carries the AD's signal?

n = 39 targets (full panel; frozen cells and predictions, seeds 42/43). Retention = (AUC_group − 0.5)/(AUC_compound − 0.5); k for the k-NN control matched to the median document size (k = 3, chemical neighbors in ECFP4 Tanimoto space). Cell C retention is undefined: the compound-level AUC is at chance, so there is no margin to retain.

| grouping | A retention | B retention | C retention |
|---|---|---|---|
| document | 0.89 | 1.00 | — |
| document_min5 | 0.75 | 0.93 | — |
| butina_04 | 0.99 | 0.92 | — |
| butina_04_min5 | 0.86 | 1.02 | — |
| butina_06 | 0.88 | 0.94 | — |
| scaffold | 0.98 | 0.96 | — |
| scaffold_min5 | 0.78 | 1.01 | — |
| knn | 0.75 | 0.98 | — |
| random | 0.37 | 0.21 | — |
| target | 0.00 | 0.00 | — |

**Verdict: FAIL** (document mean must retain clearly more than cluster mean, k-NN smoothing, and the random-group null; if cluster or k-NN retains about as much, the signal is series-level, not paper-level).

## Reconciliation with Table 3 (mechanism section)

Note added 2026-11-30. The section below was written for an earlier draft. Its within-publication AUC of 0.650, and the comparisons built on it, use an earlier definition that the paper no longer uses. The paper now reports 0.577 for condition A (SI S5.3, `R32_group_level_checks.json`). That file also holds the retention for the distance 0.6 clusters in groups of at least 5, which this report computes but does not list.

Table 3 reports a within-document AUC of 0.650 in cell A while the document-mean control retains 89% of the compound-level margin (compound 0.664 → document-mean 0.646). These are not contradictory: the within-document AUC measures discrimination *between compounds of the same paper* (signed residual labels), while the document-mean retention measures how much of the *total* (between + within) margin survives when within-paper variation is deleted. A within-document AUC of 0.650 and an 89% document-mean retention jointly mean: most of the total margin lives between papers, and the within-paper component, though above chance, is small. The mixture check is consistent with this arithmetic: combining the two channels with document-share weights predicts 0.702 against 0.655 observed on the matched subset (21 targets) — the ~0.05 gap is the imprecision of the weighted combination on a smaller subset, not a contradiction.

Notes: (i) Butina labels are computed PER CELL with deterministic sorted-SMILES ordering. CORRECTED 2026-11-26: the distance list was previously built as the UPPER triangle while RDKit's Butina.ClusterData reads isDistData as the LOWER triangle, so every distance was attached to the wrong pair and the clusters were not chemical series (only 2–32% of pairs at Tanimoto >= 0.7 shared a cluster, against 94–97% after the fix). The earlier A-cell range of 0.45–0.57 'across constructions' was an artifact of that ordering. The corrected A-cell retentions are 0.99 (Butina 0.4), 0.88 (Butina 0.6) and 0.86 (Butina 0.4, groups of >= 5); (ii) the random-group null is the mean of 5 deterministic draws per target — single draws range widely (verification: A-cell 0.39 ± 0.05, B-cell 0.20 ± 0.09 across draws), and the original hash()-salted seed was irreproducible; (iii) min5 retentions use the all-compound AUC as denominator, which is conservative (a same-sample denominator raises document_min5 to ≈0.82); (iv) the random null matches group sizes to the document-size distribution (median 3 compounds/doc) and so inherits trivial retention of small groups — compare butina_04_min5 vs document_min5 (>=5-member groups) for the non-trivial contrast; (v) scaffold means retain heavily because most Murcko scaffolds are singletons (group mean = own score); (vi) per-target constant gives AUC 0.5 by construction (retention 0).
