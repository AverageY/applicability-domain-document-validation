#!/usr/bin/env python
"""E7a variant: adds the B->C (document-step-minus-publication) contrast.

Identical to E7a_clustered_bootstrap.py (same seed, same draws, same
statistics) except that draw_stats additionally reports dBC_pooled and
dBC_equal, and the output goes to reports/E7a_dBC.json. Validation: the
dAB_*/dAC_* summaries must reproduce the frozen E7a_clustered_bootstrap.json
to draw-level identity (same RNG stream); the script checks this on load.

Output: reports/E7a_dBC.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from E7a_clustered_bootstrap import (CELLS, B, RNG, load_all, weighted_auc)  # noqa: E402


def main():
    t0 = time.time()
    data = load_all()
    names = sorted(data)
    # global document pool (same construction as E7a)
    docs_all = set()
    for t, d in data.items():
        for c in CELLS:
            docs_all.update(d[c]["doc_id"].dropna().unique())
    docs_all = sorted(docs_all)
    doc_pool = np.array(docs_all)
    doc_idx = {d: i for i, d in enumerate(doc_pool)}
    packed = {}
    for t in names:
        packed[t] = {}
        for c in CELLS:
            df = data[t][c]
            packed[t][c] = (df["y"].to_numpy(), df["s"].to_numpy(),
                            df["doc_id"].to_numpy())
    print(f"E7a-dBC: {len(names)} targets, {len(doc_pool)} documents", flush=True)

    def draw_stats():
        mult = RNG.poisson(1.0, len(doc_pool))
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
                if keep.sum() < 20:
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
        for dname, hi, lo in (("dAB", "unseen_same", "seen_same"),
                              ("dAC", "unseen_future", "seen_same"),
                              ("dBC", "unseen_future", "unseen_same")):
            for kind in ("equal", "pooled"):
                k = f"{dname}_{kind}"
                h, l = out[f"{hi}_{kind}"], out[f"{lo}_{kind}"]
                out[k] = (h - l) if (h is not None and l is not None) else None
        return out

    draws = []
    for i in range(B):
        draws.append(draw_stats())
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{B} draws ({time.time() - t0:.0f}s)", flush=True)

    def ci(key):
        vals = [d[key] for d in draws if d.get(key) is not None]
        if not vals: return None
        return [float(np.mean(vals)),
                float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]

    summary = {k: ci(k) for k in
               ["dAB_equal", "dAC_equal", "dBC_equal", "dAB_pooled", "dAC_pooled", "dBC_pooled"]}

    # validation against the frozen E7a artifact (same seed => identical draws)
    frozen = json.loads((ROOT / "reports" / "E7a_clustered_bootstrap.json").read_text())["summary"]
    ok = all(abs(summary[k][j] - frozen[k][j]) < 1e-9
             for k in ("dAB_equal", "dAC_equal", "dAB_pooled", "dAC_pooled")
             for j in range(3) if frozen.get(k))
    print(f"\n  validation vs frozen E7a: {'PASS (identical draws)' if ok else 'FAIL'}")
    for k, v in summary.items():
        if v:
            print(f"  {k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")

    out = {"summary": summary, "validated_against_E7a": ok,
           "elapsed_s": round(time.time() - t0, 1)}
    (ROOT / "reports" / "E7a_dBC.json").write_text(json.dumps(out, indent=2))
    print(f"wrote reports/E7a_dBC.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
