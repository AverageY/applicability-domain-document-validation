# E11b: fine-bin neighbor-stratified comparison (refinement of E11)

Neighbor-similarity bins refined to 0.1 width so that the A-vs-B comparison holds closeness approximately constant. 39 targets, frozen data; error = err > 1 log; pooled compound-level. B/C neighbours are other-paper by construction.

## Error rate by cell and neighbor-similarity bin

| neighbor sim bin | A n | A error | B n | B error | C n | C error |
|---|---|---|---|---|---|---|
| [0.0,0.50) | 1241 | 0.357 | 8121 | 0.400 | 16833 | 0.417 |
| [0.5,0.60) | 1191 | 0.248 | 2776 | 0.423 | 2761 | 0.359 |
| [0.6,0.70) | 2694 | 0.198 | 2015 | 0.264 | 1799 | 0.377 |
| [0.7,0.80) | 4861 | 0.114 | 903 | 0.212 | 771 | 0.285 |
| [0.8,0.90) | 2477 | 0.079 | 244 | 0.205 | 199 | 0.256 |
| [0.9,1.0] | 947 | 0.068 | 36 | 0.139 | 26 | 0.192 |

## Paired A−B error-rate gap within bins (per-target, bootstrap CI)

| bin | mean gap (B − A) | 95% CI | n targets |
|---|---|---|---|
| [0.0,0.50) | +0.055 | [-0.022, +0.130] | 33 |
| [0.5,0.60) | +0.118 | [+0.049, +0.191] | 30 |
| [0.6,0.70) | +0.088 | [+0.029, +0.157] | 29 |
| [0.7,0.80) | +0.129 | [+0.061, +0.206] | 23 |
| [0.8,0.90) | +0.181 | [+0.018, +0.384] | 8 |
| [0.9,1.0] | -0.003 | [-0.003, -0.003] | 1 |

## Coarse within-group AUCs with document-clustered CIs (>= 0.7 split)

| group | n | AUC | 95% CI |
|---|---|---|---|
| A-hi | 8285 | 0.581 | [0.555, 0.605] |
| A-lo | 5126 | 0.604 | [0.578, 0.630] |
| B-hi | 1183 | 0.498 | [0.419, 0.571] |
| B-lo | 12912 | 0.513 | [0.438, 0.590] |
| C-hi | 996 | 0.568 | [0.521, 0.606] |
| C-lo | 21393 | 0.520 | [0.489, 0.553] |

## Conclusion (pre-set wording)

**Close other-paper neighbours only PARTIALLY substitute for close same-paper neighbours.** Closeness helps strongly within each cell (B: 0.208 with a ≥ 0.7 neighbour vs 0.383 without), but at matched bin-level closeness compounds from unseen papers keep substantially higher error than seen-paper compounds (see the gap table), with four caveats: (i) A-vs-B within a bin is still a cross-set comparison; (ii) within-bin composition may still differ (the finer the bin, the less); (iii) within-group AUCs are range-restricted and mostly reflect Hi/Lo separation rather than ranking within Hi; (iv) cross-paper labels carry inter-lab noise (Landrum & Riniker 2024: 27% of minimally-curated cross-assay pairs differ by > 1 log), so a perfect neighbour can still miss by > 1 log — the A−B gap does not isolate provenance from label noise.
