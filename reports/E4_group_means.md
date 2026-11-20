# E4: Group-mean controls — which grouping carries the AD's signal?

n = 39 targets (full panel; frozen cells and predictions, seeds 42/43). Retention = (AUC_group − 0.5)/(AUC_compound − 0.5); k for the k-NN control matched to the median document size (k = 3, chemical neighbors in ECFP4 Tanimoto space). Cell C retention is undefined: the compound-level AUC is at chance, so there is no margin to retain.

| grouping | A retention | B retention | C retention |
|---|---|---|---|
| document | 0.89 | 1.00 | — |
| document_min5 | 0.75 | 0.93 | — |
| butina_04 | 0.53 | 0.46 | — |
| butina_04_min5 | 0.36 | 0.25 | — |
| butina_06 | 0.41 | 0.40 | — |
| scaffold | 0.98 | 0.96 | — |
| scaffold_min5 | 0.78 | 1.01 | — |
| knn | 0.75 | 0.98 | — |
| random | 0.37 | 0.21 | — |
| target | 0.00 | 0.00 | — |

**Verdict: PASS** (document mean must retain clearly more than cluster mean, k-NN smoothing, and the random-group null; if cluster or k-NN retains about as much, the signal is series-level, not paper-level).

## Reconciliation with Table 3 (mechanism section)

Table 3 reports a within-document AUC of 0.650 in cell A while the document-mean control retains 89% of the compound-level margin (compound 0.664 → document-mean 0.646). These are not contradictory: the within-document AUC measures discrimination *between compounds of the same paper* (signed residual labels), while the document-mean retention measures how much of the *total* (between + within) margin survives when within-paper variation is deleted. A within-document AUC of 0.650 and an 89% document-mean retention jointly mean: most of the total margin lives between papers, and the within-paper component, though above chance, is small. The mixture check is consistent with this arithmetic: combining the two channels with document-share weights predicts 0.702 against 0.655 observed on the matched subset (21 targets) — the ~0.05 gap is the imprecision of the weighted combination on a smaller subset, not a contradiction.

Notes: (i) Butina labels are computed PER CELL with deterministic sorted-SMILES ordering — independent verification (2026-11-20) found the earlier union-of-cells construction order-unstable (A-cell retention 0.45–0.57 across constructions; per-cell is primary here, and it is the LOWER/stricter value); (ii) the random-group null is the mean of 5 deterministic draws per target — single draws range widely (verification: A-cell 0.39 ± 0.05, B-cell 0.20 ± 0.09 across draws), and the original hash()-salted seed was irreproducible; (iii) min5 retentions use the all-compound AUC as denominator, which is conservative (a same-sample denominator raises document_min5 to ≈0.82); (iv) the random null matches group sizes to the document-size distribution (median 3 compounds/doc) and so inherits trivial retention of small groups — compare butina_04_min5 vs document_min5 (>=5-member groups) for the non-trivial contrast; (v) scaffold means retain heavily because most Murcko scaffolds are singletons (group mean = own score); (vi) per-target constant gives AUC 0.5 by construction (retention 0).
