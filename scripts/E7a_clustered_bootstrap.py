#!/usr/bin/env python
"""E7a: Clustered bootstrap respecting shared documents across targets.

Headline CIs so far resample targets independently. But documents (papers) are
shared across targets: one profiling paper measures many kinases, so per-target
AD AUCs are not independent. This script:

  1. Builds the target-document bipartite graph from the frozen cell data.
  2. Reports its connected-component structure.
  3. Resamples DOCUMENTS globally (with replacement), weighting each test
     compound by its document's multiplicity in the draw, and recomputes the
     headline pooled AUCs (equal-target and compound-pooled) and the
     A->B / A->C deltas with 2,000 draws.

If the graph is dominated by one giant component (likely), document-level
resampling is the only valid unit; we report both the structure and the
resulting (wider) CIs.

Output: reports/E7a_clustered_bootstrap.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS

CELLS = ["seen_same", "unseen_same", "unseen_future"]
B = 2000
RNG = np.random.default_rng(42)

def load_all():
    data = {}
    for c in CELLS:
        for p in PROCESSED.glob(f"panel_ad_lgbm_*_{c}.csv"):
            if not p.name.endswith(f"_{c}.csv"): continue
            t = p.name[len("panel_ad_lgbm_"):-len(f"_{c}.csv")]
            df = pd.read_csv(p)
            df["y"] = (df["err"] > 1.0).astype(int)
            df["s"] = 1.0 - df["sim"]
            data.setdefault(t, {})[c] = df
    return {t: d for t, d in data.items() if len(d) == 3}

def weighted_auc(y, s, w):
    """AUC with sample weights (compound-pooled, doc-multiplicity weights)."""
    if y.sum() == 0 or (~y.astype(bool)).sum() == 0:
        return None
    return float(roc_auc_score(y, s, sample_weight=w))

def main():
    t0 = time.time()
    data = load_all()
    names = sorted(data)
    print(f"E7a: {len(names)} targets", flush=True)

    # ---- 1. bipartite graph structure ----
    edges = set()
    for t, d in data.items():
        docs = set()
        for c in CELLS:
            docs.update(d[c]["doc_id"].dropna().unique())
        for doc in docs:
            edges.add((t, doc))
    targets = sorted({e[0] for e in edges})
    docs_all = sorted({e[1] for e in edges})
    adj = {t: set() for t in targets}
    doc2t = {}
    for t, doc in edges:
        adj[t].add(doc)
        doc2t.setdefault(doc, set()).add(t)
    # connected components over documents (union targets sharing a doc)
    parent = {d: d for d in docs_all}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for doc, ts in doc2t.items():
        # union all docs that share any target with `doc`
        for t in ts:
            for other_doc in adj[t]:
                ra, rb = find(doc), find(other_doc)
                if ra != rb:
                    parent[ra] = rb
    comp_sizes = {}
    for d in docs_all:
        comp_sizes.setdefault(find(d), []).append(d)
    sizes = sorted((len(v) for v in comp_sizes.values()), reverse=True)
    n_shared_docs = sum(1 for d, ts in doc2t.items() if len(ts) > 1)
    print(f"  {len(docs_all)} unique documents, {n_shared_docs} measured >1 target")
    print(f"  {len(sizes)} connected components, largest sizes: {sizes[:5]}")

    # ---- 2. document-resampled bootstrap ----
    # per (target, cell): arrays of y, s, doc
    packed = {}
    for t in names:
        packed[t] = {}
        for c in CELLS:
            df = data[t][c]
            packed[t][c] = (df["y"].to_numpy(), df["s"].to_numpy(),
                            df["doc_id"].to_numpy())

    # global document pool
    doc_pool = np.array(sorted(docs_all))
    doc_idx = {d: i for i, d in enumerate(doc_pool)}

    def draw_stats():
        mult = RNG.poisson(1.0, len(doc_pool))  # multiplicity of each doc (0 = dropped)
        # equal-target pooled
        aucs = {c: [] for c in CELLS}
        pooled_y = {c: [] for c in CELLS}
        pooled_s = {c: [] for c in CELLS}
        pooled_w = {c: [] for c in CELLS}
        for t in names:
            for c in CELLS:
                y, s, d = packed[t][c]
                w = np.array([mult[doc_idx[dd]] if dd in doc_idx else 1
                              for dd in d], dtype=float)
                keep = w > 0
                if keep.sum() < 20:  # target-cell vanished in this draw
                    continue
                yy, ss, ww = y[keep], s[keep], w[keep]
                if yy.sum() < 3 or (~yy.astype(bool)).sum() < 3:
                    continue
                aucs[c].append(weighted_auc(yy, ss, ww))
                pooled_y[c].append(yy); pooled_s[c].append(ss); pooled_w[c].append(ww)
        out = {}
        for c in CELLS:
            if not aucs[c]:
                out[f"{c}_equal"] = None
                out[f"{c}_pooled"] = None
                continue
            out[f"{c}_equal"] = float(np.mean(aucs[c]))
            out[f"{c}_pooled"] = weighted_auc(np.concatenate(pooled_y[c]),
                                              np.concatenate(pooled_s[c]),
                                              np.concatenate(pooled_w[c]))
        # deltas
        out["dAB_equal"] = (out["unseen_same_equal"] - out["seen_same_equal"]
                            if out["seen_same_equal"] is not None and out["unseen_same_equal"] is not None else None)
        out["dAC_equal"] = (out["unseen_future_equal"] - out["seen_same_equal"]
                            if out["seen_same_equal"] is not None and out["unseen_future_equal"] is not None else None)
        out["dAB_pooled"] = (out["unseen_same_pooled"] - out["seen_same_pooled"]
                             if out["seen_same_pooled"] is not None and out["unseen_same_pooled"] is not None else None)
        out["dAC_pooled"] = (out["unseen_future_pooled"] - out["seen_same_pooled"]
                             if out["seen_same_pooled"] is not None and out["unseen_future_pooled"] is not None else None)
        return out

    draws = []
    for i in range(B):
        draws.append(draw_stats())
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{B} draws ({time.time()-t0:.0f}s)", flush=True)

    def ci(key):
        vals = [d[key] for d in draws if d.get(key) is not None]
        if not vals: return None
        return [float(np.mean(vals)),
                float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]

    summary = {k: ci(k) for k in
               ["seen_same_equal", "unseen_same_equal", "unseen_future_equal",
                "dAB_equal", "dAC_equal", "dAB_pooled", "dAC_pooled"]}

    print("\n  document-resampled bootstrap (mean [95% CI]):")
    for k, v in summary.items():
        if v: print(f"    {k:24} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")

    out = {"n_targets": len(names), "n_docs": len(docs_all),
           "n_docs_multi_target": n_shared_docs,
           "n_components": len(sizes), "largest_components": sizes[:5],
           "n_boot": B, "summary": summary,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E7a_clustered_bootstrap.json").write_text(json.dumps(out, indent=2))

    lines = ["# E7a: Document-clustered bootstrap", "",
             f"n = {len(names)} targets, {len(docs_all)} unique documents "
             f"({n_shared_docs} measured on >1 target), {B} document-resampled draws.", "",
             f"Connected components: {len(sizes)}; largest: {sizes[:5]}. "
             "Documents, not targets, are the resampling unit.", "",
             "| statistic | mean | 95% CI |", "|---|---|---|"]
    labels = {"seen_same_equal": "AUC cell A (equal-target)", "unseen_same_equal": "AUC cell B (equal-target)",
              "unseen_future_equal": "AUC cell C (equal-target)", "dAB_equal": "Δ A→B (equal-target)",
              "dAC_equal": "Δ A→C (equal-target)", "dAB_pooled": "Δ A→B (compound-pooled)",
              "dAC_pooled": "Δ A→C (compound-pooled)"}
    for k, lab in labels.items():
        v = summary[k]
        if v: lines.append(f"| {lab} | {v[0]:+.3f} | [{v[1]:+.3f}, {v[2]:+.3f}] |")
    (REPORTS / "E7a_clustered_bootstrap.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote reports/E7a_clustered_bootstrap.md ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
