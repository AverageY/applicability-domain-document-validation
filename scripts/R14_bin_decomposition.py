#!/usr/bin/env python
"""R14: bin-level decomposition of the A->B AD drop into two single-factor
counterfactuals (manuscript section 3.6).

The A->B drop in AD AUC can come from two places that co-occur:

  (1) RANGE RESTRICTION. Holding out publications moves test compounds out of
      the steep high-similarity bins into the flat low-similarity ones. The
      relationship between similarity and error is unchanged; only where the
      compounds sit changes.

  (2) WITHIN-BIN ERROR-FLOOR ELEVATION. At matched similarity, compounds from
      unseen publications simply err more often, which compresses the AD's
      dynamic range.

Each counterfactual substitutes ONE of the two factors and holds the other at
its condition-A value, so the two shares are NOT a partition and do not sum to
100%. Each answers "if only this had changed, how much of the drop appears?".

Reads reports/fig_similarity_bins.json (produced by scripts/fig_similarity_bins.py).
Writes reports/R14_bin_decomposition.json and .md

Tier 1: offline, from frozen artifacts. No raw data, no refitting.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import REPORTS  # noqa: E402

CELL_A, CELL_B = "seen_same", "unseen_same"


def binned_auc(n, p):
    """AUC for flagging errors using 1 - similarity, from binned data.

    n[b] = compounds in bin b, p[b] = their error rate. Bins are ordered by
    increasing similarity, so a LOWER bin index carries a HIGHER risk score.
    Compounds inside a bin share a score, so those pairs are ties and score 0.5.
    """
    n = np.asarray(n, dtype=float)
    p = np.asarray(p, dtype=float)
    pos, neg = n * p, n * (1.0 - p)
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    # correctly ranked: positive in a lower (higher-risk) bin than the negative
    concordant = sum(pos[i] * neg[i + 1:].sum() for i in range(len(n) - 1))
    ties = float((pos * neg).sum())
    return float((concordant + 0.5 * ties) / (P * N))


def main():
    src = json.loads((REPORTS / "fig_similarity_bins.json").read_text())
    edges = src["edges"]
    labels = [b["bin"] for b in src["cells"][CELL_A]["bins"]]

    nA = [b["n"] for b in src["cells"][CELL_A]["bins"]]
    pA = [b["error_rate"] for b in src["cells"][CELL_A]["bins"]]
    nB = [b["n"] for b in src["cells"][CELL_B]["bins"]]
    pB = [b["error_rate"] for b in src["cells"][CELL_B]["bins"]]

    auc_A = binned_auc(nA, pA)
    auc_B = binned_auc(nB, pB)
    drop = auc_A - auc_B

    # counterfactual 1: condition A's error curve on condition B's distribution
    auc_cf_range = binned_auc(nB, pA)
    # counterfactual 2: condition B's error curve on condition A's distribution
    auc_cf_floor = binned_auc(nA, pB)

    share_range = (auc_A - auc_cf_range) / drop
    share_floor = (auc_A - auc_cf_floor) / drop

    ratio = [(b / a if a > 0 else None) for a, b in zip(pA, pB)]

    out = {
        "definition": "single-factor counterfactuals on the binned A->B AD AUC drop; "
                      "shares are NOT a partition and need not sum to 1",
        "edges": edges,
        "bins": labels,
        "binned_auc": {"A": auc_A, "B": auc_B, "drop": drop},
        "counterfactual": {
            "range_restriction": {
                "description": "A's error curve applied to B's similarity distribution",
                "auc": auc_cf_range, "share_of_drop": share_range,
            },
            "error_floor_elevation": {
                "description": "B's error curve applied to A's similarity distribution",
                "auc": auc_cf_floor, "share_of_drop": share_floor,
            },
        },
        "within_bin_error_ratio_B_over_A": dict(zip(labels, ratio)),
        "n_by_bin": {"A": nA, "B": nB},
        "error_rate_by_bin": {"A": pA, "B": pB},
        "note": "shares sum to %.0f%% because the two factors interact: the error "
                "floor rises most in exactly the high-similarity bins that "
                "publication holdout empties" % (100 * (share_range + share_floor)),
    }
    (REPORTS / "R14_bin_decomposition.json").write_text(json.dumps(out, indent=2))

    md = [
        "# R14. Bin-level decomposition of the A->B AD drop", "",
        f"Binned pooled AUC: A = {auc_A:.3f}, B = {auc_B:.3f}, drop = {drop:.3f}.", "",
        "| counterfactual | what is substituted | AUC | share of drop |",
        "|---|---|---|---|",
        f"| range restriction | B's similarity distribution, A's error curve | "
        f"{auc_cf_range:.3f} | {100*share_range:.0f}% |",
        f"| error-floor elevation | A's similarity distribution, B's error curve | "
        f"{auc_cf_floor:.3f} | {100*share_floor:.0f}% |",
        "",
        "The two shares are single-factor counterfactuals, not a partition. They",
        "sum to more than 100% because the factors interact.", "",
        "| bin | n (A) | n (B) | error rate A | error rate B | B/A |",
        "|---|---|---|---|---|---|",
    ]
    for lab, a_n, b_n, a_p, b_p, r in zip(labels, nA, nB, pA, pB, ratio):
        md.append(f"| {lab} | {a_n} | {b_n} | {a_p:.3f} | {b_p:.3f} | "
                  f"{r:.2f} |" if r else f"| {lab} | {a_n} | {b_n} | {a_p:.3f} | {b_p:.3f} | - |")
    (REPORTS / "R14_bin_decomposition.md").write_text("\n".join(md) + "\n")

    print(f"binned AUC  A={auc_A:.4f}  B={auc_B:.4f}  drop={drop:.4f}")
    print(f"range restriction : AUC {auc_cf_range:.4f}  share {100*share_range:.1f}%")
    print(f"error-floor       : AUC {auc_cf_floor:.4f}  share {100*share_floor:.1f}%")
    print(f"sum of shares     : {100*(share_range+share_floor):.1f}%")
    print("wrote reports/R14_bin_decomposition.{json,md}")


if __name__ == "__main__":
    main()
