#!/usr/bin/env python
"""R7: how much does scaffold-disjoint pruning remove from conditions B and C?

Conditions B and C are matched to condition A's scaffold-disjointness by
dropping, from the held-out/future test set, any compound whose Bemis-Murcko
scaffold also appears in training. In prospective deployment that pruning is
not available, so reviewers need the size of the effect. This script counts,
per target, the test compounds before and after the scaffold filter in
conditions B (publication holdout) and C (temporal holdout).

Same construction and seed as document_split_matched.py.
Output: reports/R7_prune_fractions.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS  # noqa: E402
from document_split_matched import (CUT, FRAC, SEED, build, future_cell,  # noqa: E402
                                    unseen_cell)


def unseen_counts(pre):
    docs = pre["doc_id"].unique().tolist()
    rng = np.random.default_rng(SEED)
    rng.shuffle(docs)
    target = FRAC * len(pre)
    test_docs, n = [], 0
    for d in docs:
        test_docs.append(d)
        n += int((pre["doc_id"] == d).sum())
        if n >= target:
            break
    train = pre[~pre["doc_id"].isin(test_docs)].copy()
    test_pre = pre[pre["doc_id"].isin(test_docs)].copy()
    shared = set(train["scaffold"].dropna()) & set(test_pre["scaffold"].dropna())
    test_post = test_pre[~test_pre["scaffold"].isin(shared)].copy()
    return len(test_pre), len(test_post), int(test_pre["doc_id"].nunique()), int(test_post["doc_id"].nunique())


def main() -> None:
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])
    per = {}
    for name in names:
        try:
            pre, fut = build(name, CUT)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        b_pre, b_post, b_docs_pre, b_docs_post = unseen_counts(pre)
        shared = set(pre["scaffold"].dropna()) & set(fut["scaffold"].dropna())
        c_post = fut[~fut["scaffold"].isin(shared)]
        per[name] = {
            "B_test_before_prune": b_pre, "B_test_after_prune": b_post,
            "B_docs_before_prune": b_docs_pre, "B_docs_after_prune": b_docs_post,
            "C_test_before_prune": int(len(fut)), "C_test_after_prune": int(len(c_post)),
        }
        print(f"  {name:9} B {b_pre:5d}->{b_post:5d} ({(1 - b_post / max(b_pre, 1)) * 100:5.1f}% pruned)"
              f"  C {len(fut):5d}->{len(c_post):5d} ({(1 - len(c_post) / max(len(fut), 1)) * 100:5.1f}% pruned)",
              flush=True)

    def agg(key):
        return int(np.sum([r[key] for r in per.values()]))

    pooled = {
        "n_targets": len(per),
        "B_test_before_prune": agg("B_test_before_prune"),
        "B_test_after_prune": agg("B_test_after_prune"),
        "C_test_before_prune": agg("C_test_before_prune"),
        "C_test_after_prune": agg("C_test_after_prune"),
    }
    pooled["B_pruned_fraction"] = 1 - pooled["B_test_after_prune"] / max(pooled["B_test_before_prune"], 1)
    pooled["C_pruned_fraction"] = 1 - pooled["C_test_after_prune"] / max(pooled["C_test_before_prune"], 1)
    pooled["B_target_mean_pruned_fraction"] = float(np.mean(
        [1 - r["B_test_after_prune"] / max(r["B_test_before_prune"], 1) for r in per.values()]))
    pooled["C_target_mean_pruned_fraction"] = float(np.mean(
        [1 - r["C_test_after_prune"] / max(r["C_test_before_prune"], 1) for r in per.values()]))
    out = {"pooled": pooled, "per_target": per, "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R7_prune_fractions.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(pooled, indent=1))
    print("wrote reports/R7_prune_fractions.json")


if __name__ == "__main__":
    main()
