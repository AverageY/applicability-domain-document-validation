# Ki / Kd vs IC50 — exploratory analysis

## Unique BTK compounds per measurement type

- IC50: **12,785** unique compounds
- Ki: **983** unique compounds
- Kd: **327** unique compounds
- EC50: **445** unique compounds

## Agreement with IC50 (per-compound medians)

| comparison | n | median Δ | IQR | MAE | Pearson r | Spearman ρ | |Δ|≤0.5 | |Δ|>1.0 |
|---|---|---|---|---|---|---|---|---|
| Ki − IC50 | 86 | -0.08 | 1.81 | 1.00 | 0.664 | 0.438 | 29% | 51% |
| Kd − IC50 | 51 | +0.29 | 1.14 | 0.82 | 0.850 | 0.791 | 47% | 25% |
| EC50 − IC50 | 27 | -0.62 | 0.93 | 0.72 | 0.801 | 0.721 | 37% | 19% |
| Ki − Kd | 46 | +0.20 | 0.48 | 0.63 | 0.888 | 0.513 | 48% | 15% |

## Coverage gained by pooling

- compounds with IC50 only: **12,657**
- compounds with Ki but no IC50: **897**
- compounds with Kd but no IC50: **276**
- compounds with any affinity (IC50 ∪ Ki ∪ Kd): **13,921**

## Cheng–Prusoff sensitivity

If `[S]/Km` (or `[L]/Kd`) is unknown, the IC50→Ki offset is a *constant per assay*, not per compound:

| [S]/Km | IC50 / Ki | log10 offset |
|---|---|---|
| 0.1 | 1.1× | 0.04 |
| 0.3 | 1.3× | 0.11 |
| 1.0 | 2.0× | 0.30 |
| 3.0 | 4.0× | 0.60 |
| 10.0 | 11.0× | 1.04 |

A fixed correction would be wrong for any compound measured under a different substrate concentration — which is most of them.