# R10: Can the AD gate be calibrated honestly?

Cutoff chosen on a publication-disjoint calibration half under the criterion "most permissive cutoff with inside-domain error ≤ 15%", then scored on the evaluation half. 20 publication splits per condition, seed 42; LightGBM, all 39 panel targets, labels err > 1 log.

| condition | cutoff found in | cutoff (median) | eval coverage | promised error | delivered error | optimism |
|---|---|---|---|---|---|---|
| A: publications seen (conventional) | 20/20 | 0.300 | 0.970 | 0.149 | 0.147 | -0.002 |
| B: publications withheld | 13/20 | 0.800 | 0.023 | 0.130 | 0.270 | +0.140 |
| C: future publications | 7/20 | 0.850 | 0.003 | 0.124 | 0.246 | +0.122 |

Optimism = evaluation inside-domain error − calibration inside-domain error; positive means the gate delivers worse accuracy than the cutoff promised. 95% intervals are percentiles over the feasible splits.

- **A**, publications seen (conventional): feasible in 20/20 splits, cutoff 0.300 (range 0.200–0.475); optimism -0.002 [-0.024, +0.017]; honest inside/outside gap on the evaluation half +0.300 [+0.220, +0.491].
- **B**, publications withheld: feasible in 13/20 splits, cutoff 0.800 (range 0.700–0.900); optimism +0.140 [+0.016, +0.228]; honest inside/outside gap on the evaluation half +0.128 [+0.051, +0.186].
- **C**, future publications: feasible in 7/20 splits, cutoff 0.850 (range 0.850–0.875); optimism +0.122 [+0.048, +0.189]; honest inside/outside gap on the evaluation half +0.160 [+0.113, +0.217].

Robustness over 5 seeds (42, 43, 7, 2024, 12345), each a full 20-split run:

- **A**: feasible in 20 of 20 splits; optimism -0.004 to +0.008; evaluation coverage 0.962–0.983.
- **B**: feasible in 12–14 of 20 splits; optimism +0.071 to +0.140; evaluation coverage 0.007–0.029.
- **C**: feasible in 5–9 of 20 splits; optimism +0.119 to +0.138; evaluation coverage 0.003–0.005.

**Verdict: CALIBRATION-IS-CONDITION-DEPENDENT — under conventional validation the gate calibrates honestly, but under publication holdout and on future data a cutoff meeting the same promise is often unavailable and, where available, optimistic. Table 9's separation figures are optimistic for exactly the conditions that matter.**

Pre-set reading: the gate calibrates honestly in a condition if a cutoff is found in every split and |optimism| < 0.02; it fails if a cutoff is missing in a quarter or more of the splits OR optimism exceeds 0.05. Observed: A 20/20 feasible, optimism -0.002; B 13/20 feasible, optimism +0.140; C 7/20 feasible, optimism +0.122.
