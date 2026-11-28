#!/usr/bin/env python
"""R37: ranges for the expected counts of the across-publication shuffle. Fits no model.

R24 saves, for each target-condition pair, the probability of an AUC below 0.45
under that shuffle, and sums them into an expected count. This gives the spread
of that count IF the pairs are independent: the exact Poisson-binomial
distribution, and its central 95% (2.5th to 97.5th percentile). No random
numbers. Independence is an approximation: pairs can share publications and
data, and each probability comes from a finite number of shuffles. Added after
the counts were written up.

Control, which stops the run if it fails: each expected count must reproduce
R24's.

Reads reports/R24_resampling_diagnostics.json. Writes reports/R37_below_line_ranges.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import REPORTS  # noqa: E402

LOW, HIGH = 0.025, 0.975


def distribution(probabilities) -> np.ndarray:
    """P(count = k) for independent events with the given probabilities."""
    dist = np.array([1.0])
    for p in probabilities:
        dist = np.convolve(dist, [1.0 - p, p])
    return dist


def row(probabilities, observed: int) -> dict:
    cdf = np.cumsum(distribution(probabilities))
    return {"n_pairs": len(probabilities), "observed": int(observed),
            "expected": float(np.sum(probabilities)),
            "low": int(np.searchsorted(cdf, LOW)), "high": int(np.searchsorted(cdf, HIGH)),
            "p_count_at_most_observed": float(cdf[observed])}


def main() -> None:
    saved = json.loads((REPORTS / "R24_resampling_diagnostics.json").read_text())["block_permutation"]
    out = {"source": "R24_resampling_diagnostics.json", "assumption": "pairs independent",
           "range": [LOW, HIGH], "cells": {}}
    every = []
    for cell, pairs in saved["cells"].items():
        p = [v["p_below_block_null"] for v in pairs.values()]
        every += p
        r = row(p, saved["per_cell"][cell]["observed_below"])
        if abs(r["expected"] - saved["per_cell"][cell]["expected_below_block_null"]) > 0.005:
            raise SystemExit(f"control failed: expected count in {cell}")
        out["cells"][cell] = r
    out["total"] = row(every, saved["total"]["observed_below"])
    if abs(out["total"]["expected"] - saved["total"]["expected_below_block_null"]) > 0.005:
        raise SystemExit("control failed: total expected count")
    (REPORTS / "R37_below_line_ranges.json").write_text(json.dumps(out, indent=2))
    for name, r in list(out["cells"].items()) + [("total", out["total"])]:
        print(f"{name:14} observed {r['observed']:2d} | expected {r['expected']:5.2f} | "
              f"95% {r['low']} to {r['high']} | P(<= observed) {r['p_count_at_most_observed']:.4f}")


if __name__ == "__main__":
    main()
