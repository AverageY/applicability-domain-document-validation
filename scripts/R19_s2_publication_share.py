#!/usr/bin/env python
"""R19: in condition S2, the share of test publications that still contribute
training compounds.

Condition S2 removes Butina families and every training molecule close to a
test molecule, while keeping the publications. The manuscript uses this share
to argue that S2's collapse is not produced by removing same-paper chemistry as
such. E3's build_S2 already computes it as doc_overlap_frac and discards it, so
the number had no artifact behind it.

This reuses E3's own helpers, so the construction is identical, and it fits no
model: build_S2 only prunes. n_match and B's median similarity are read from
the frozen E3 artifact so nothing is re-derived.

Tier 2: needs data/raw/chembl/. Writes only reports/R19_s2_publication_share.*
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from btkml.config import REPORTS  # noqa: E402
from E3_cell_S_audit import (build, CUT, morgan_fp, butina_labels_from_fps,   # noqa: E402
                             cluster_holdout, build_S2)


def main():
    t0 = time.time()
    frozen = json.loads((REPORTS / "E3_cell_S_audit.json").read_text())["per_target"]
    per, vals = {}, []
    names = sorted(frozen)
    for i, name in enumerate(names, 1):
        try:
            pre, _ = build(name, CUT)
            fps = [morgan_fp(s) for s in pre["smiles"].tolist()]
            valid = [k for k, f in enumerate(fps) if f is not None]
            pre_v = pre.iloc[valid].reset_index(drop=True)
            fps_v = [fps[k] for k in valid]
            labels04 = butina_labels_from_fps(fps_v, len(fps_v), 0.4)
            pre_v["cluster_id"] = labels04
            _, te_s, tc04 = cluster_holdout(pre_v, labels04)
            s2 = build_S2(pre_v, tc04, te_s, int(frozen[name]["n_match"]),
                          float(frozen[name]["B"]["median_sim"]))
            if s2 is None:
                print(f"  [{i}/{len(names)}] {name}: S2 not viable", flush=True); continue
            f = float(s2["doc_overlap_frac"])
            per[name] = {"doc_overlap_frac": f, "n_train": s2["n_train"], "tau": s2["tau"]}
            vals.append(f)
            print(f"  [{i}/{len(names)}] {name} {100*f:.1f}%", flush=True)
        except Exception as e:
            print(f"  [{i}/{len(names)}] skip {name}: {type(e).__name__}: {e}", flush=True)

    res = {"definition": "share of S2 test publications contributing at least one "
                         "training compound (build_S2 doc_overlap_frac)",
           "n_targets": len(vals), "mean": float(np.mean(vals)),
           "median": float(np.median(vals)), "min": float(np.min(vals)),
           "max": float(np.max(vals)), "per_target": per,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R19_s2_publication_share.json").write_text(json.dumps(res, indent=2))
    print(f"\nS2 test publications contributing training compounds:")
    print(f"  mean {100*res['mean']:.1f}%  median {100*res['median']:.1f}%  "
          f"range {100*res['min']:.1f}-{100*res['max']:.1f}%  (n={len(vals)})")
    print("wrote reports/R19_s2_publication_share.json")


if __name__ == "__main__":
    main()
