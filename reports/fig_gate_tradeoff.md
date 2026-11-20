# Similarity-gate coverage/accuracy trade-off (Table 9)

similarity cutoff sweep: coverage and the rate of errors above 1 log inside and outside the domain, 39 targets pooled by compound, LightGBM.

Table 9's four sampled cutoffs:

| cutoff | A: coverage / err in / err out | B: coverage / err in / err out | C: coverage / err in / err out |
|---|---|---|---|
| 0.35 | 96% / 0.144 / 0.408 | 69% / 0.372 / 0.362 | 62% / 0.391 / 0.415 |
| 0.50 | 91% / 0.135 / 0.357 | 42% / 0.326 / 0.400 | 25% / 0.350 / 0.417 |
| 0.60 | 82% / 0.123 / 0.303 | 23% / 0.243 / 0.406 | 12% / 0.341 / 0.409 |
| 0.70 | 62% / 0.098 / 0.248 | 8% / 0.208 / 0.383 | 4% / 0.277 / 0.406 |

Separation (outside-domain error minus inside-domain error) at the same cutoffs; a gate that works is well above zero:

| cutoff | A | B | C |
|---|---|---|---|
| 0.35 | +0.263 | -0.010 | +0.024 |
| 0.50 | +0.222 | +0.073 | +0.066 |
| 0.60 | +0.181 | +0.163 | +0.067 |
| 0.70 | +0.150 | +0.175 | +0.129 |
