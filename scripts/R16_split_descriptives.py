#!/usr/bin/env python
"""R16: descriptives of the split construction itself.

These numbers describe how the evaluation cells are BUILT, not what the models
or the AD then do. They were previously computed during construction and never
persisted, so the manuscript quoted them with no artifact behind them.

Reported here:
  * condition B: the realised share of compounds withheld, which overshoots the
    20% target because whole publications are withheld;
  * condition A: the share of compounds that land in the test set, which varies
    because scaffold groups differ in size;
  * scaffold pruning: the share of held-out molecules dropped from conditions B
    and C because their scaffold also appears in training, AND how close those
    dropped molecules were to training. The second part matters because pruning
    preferentially removes molecules with close neighbours, which inflates the
    measured A->B drop. The manuscript lists this as an unquantified limitation.

Tier 2: needs data/raw/chembl/. Writes only reports/R16_split_descriptives.*
and reads nothing it modifies.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from btkml.ad import fingerprint_matrix, max_tanimoto      # noqa: E402
from btkml.config import REPORTS                            # noqa: E402
from document_split_matched import CUT, FRAC, SEED, build, seen_cell, future_cell  # noqa: E402

GE = 0.7


def neigh_share(test_df, train_df, thr=GE):
    """Share of test molecules with a training neighbour at >= thr Tanimoto."""
    if len(test_df) == 0 or len(train_df) == 0:
        return None
    rm, rs = fingerprint_matrix(train_df["smiles"].tolist())
    qm, qs = fingerprint_matrix(test_df["smiles"].tolist())
    return float((max_tanimoto(qm, qs, rm, rs) >= thr).mean())


def main():
    t0 = time.time()
    names = sorted(json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"])
    per = {}
    for i, name in enumerate(names, 1):
        try:
            pre, fut = build(name, CUT)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True); continue
        rec = {}

        # ---- condition A test share ----
        tr_a, te_a = seen_cell(pre)
        rec["A_test_share"] = len(te_a) / len(pre)

        # ---- condition B realised holdout share (before scaffold pruning) ----
        docs = pre["doc_id"].unique().tolist()
        rng = np.random.default_rng(SEED); rng.shuffle(docs)
        target, test_docs, n = FRAC * len(pre), [], 0
        for d in docs:
            test_docs.append(d); n += int((pre["doc_id"] == d).sum())
            if n >= target: break
        in_test = pre["doc_id"].isin(test_docs)
        rec["B_holdout_share"] = float(in_test.mean())

        # ---- scaffold pruning in B, and what it removes ----
        tr_b, te_b_raw = pre[~in_test].copy(), pre[in_test].copy()
        shared_b = set(tr_b["scaffold"].dropna()) & set(te_b_raw["scaffold"].dropna())
        pruned_b = te_b_raw[te_b_raw["scaffold"].isin(shared_b)]
        kept_b = te_b_raw[~te_b_raw["scaffold"].isin(shared_b)]
        rec["B_prune_share"] = len(pruned_b) / len(te_b_raw) if len(te_b_raw) else None
        # the share the manuscript quotes is the post-pruning survivor share,
        # not the share of compounds whose publication was withheld
        rec["B_holdout_share_post_prune"] = len(kept_b) / len(pre)
        rec["B_pruned_ge07"] = neigh_share(pruned_b, tr_b)
        rec["B_kept_ge07"] = neigh_share(kept_b, tr_b)

        # ---- scaffold pruning in C ----
        shared_c = set(pre["scaffold"].dropna()) & set(fut["scaffold"].dropna())
        pruned_c = fut[fut["scaffold"].isin(shared_c)]
        kept_c = fut[~fut["scaffold"].isin(shared_c)]
        rec["C_prune_share"] = len(pruned_c) / len(fut) if len(fut) else None
        rec["C_pruned_ge07"] = neigh_share(pruned_c, pre)
        rec["C_kept_ge07"] = neigh_share(kept_c, pre)
        per[name] = rec
        print(f"  [{i}/{len(names)}] {name}", flush=True)

    def agg(k):
        v = [r[k] for r in per.values() if r.get(k) is not None]
        if not v: return None
        lo = min(per, key=lambda t: per[t].get(k, 9e9) if per[t].get(k) is not None else 9e9)
        hi = max(per, key=lambda t: per[t].get(k, -9e9) if per[t].get(k) is not None else -9e9)
        return {"mean": float(np.mean(v)), "median": float(np.median(v)),
                "min": float(np.min(v)), "min_target": lo,
                "max": float(np.max(v)), "max_target": hi, "n": len(v)}

    out = {"definition": "construction-side descriptives of the three evaluation cells",
           "cut": CUT, "frac": FRAC, "seed": SEED, "n_targets": len(per),
           "ge_threshold": GE,
           "summary": {k: agg(k) for k in
                       ("A_test_share","B_holdout_share","B_holdout_share_post_prune",
                        "B_prune_share","B_pruned_ge07",
                        "B_kept_ge07","C_prune_share","C_pruned_ge07","C_kept_ge07")},
           "per_target": per, "elapsed_s": round(time.time()-t0,1)}
    (REPORTS / "R16_split_descriptives.json").write_text(json.dumps(out, indent=2))
    s = out["summary"]
    print("\n--- condition B realised holdout share ---")
    print(f"  publication withheld (pre-prune) : mean {100*s['B_holdout_share']['mean']:.1f}%  "
          f"median {100*s['B_holdout_share']['median']:.1f}%")
    pp = s['B_holdout_share_post_prune']
    print(f"  survives into the test set       : mean {100*pp['mean']:.1f}%  median {100*pp['median']:.1f}%"
          "   <- the share the manuscript quotes")
    for t in ("CDK9","AURKA","BRAF","AKT1"):
        if t in per: print(f"  {t:<6} {100*per[t]['B_holdout_share_post_prune']:.1f}%")
    print("\n--- condition A test share ---")
    a = s["A_test_share"]
    print(f"  mean {100*a['mean']:.1f}%  median {100*a['median']:.1f}%  "
          f"min {100*a['min']:.1f}% ({a['min_target']})  max {100*a['max']:.1f}% ({a['max_target']})")
    print("\n--- scaffold pruning, and the bias it creates ---")
    for c in ("B","C"):
        print(f"  condition {c}: prunes {100*s[c+'_prune_share']['mean']:.1f}% of held-out molecules; "
              f">=0.7 neighbour in pruned {100*s[c+'_pruned_ge07']['mean']:.1f}% vs kept "
              f"{100*s[c+'_kept_ge07']['mean']:.1f}%")
    print(f"\nwrote reports/R16_split_descriptives.json  ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
