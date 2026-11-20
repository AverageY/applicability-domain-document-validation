#!/usr/bin/env python
"""R2: Close-neighbour shares (>= 0.7 and >= 0.6) for cells A, S, S2, B on the
23-target E3 subset — the number the external review demanded in the main
text ('report the share of S test compounds with a >= 0.7 neighbour').

No model fits: rebuilds the E3 cells (frozen seeds, E3's stored tau and
n_match), computes max-Tanimoto to each cell's actual (size-matched) training
rows. Reproduces E3's >0.6 shares as a cross-check.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import REPORTS  # noqa: E402
from document_split_matched import CUT, SEED, build, seen_cell, unseen_cell  # noqa: E402
from E3_cell_S_audit import butina_labels_from_fps, morgan_fp, cluster_holdout, build_S2  # noqa: E402


def sim_matrix(q_mat, q_sums, ref_mat, ref_sums, chunk=200):
    ref32 = ref_mat.astype(np.float32)
    out = np.zeros((len(q_mat), len(ref_mat)), dtype=np.float32)
    for i in range(0, len(q_mat), chunk):
        q = q_mat[i:i + chunk].astype(np.float32)
        inter = q @ ref32.T
        denom = q_sums[i:i + chunk, None] + ref_sums[None, :] - inter
        out[i:i + chunk] = inter / np.maximum(denom, 1e-6)
    return out


def shares(te, tr_sampled):
    m, s = fingerprint_matrix(tr_sampled["smiles"].tolist())
    qm, qs = fingerprint_matrix(te["smiles"].tolist())
    sim = sim_matrix(qm, qs, m, s).max(axis=1)
    return {"share_ge_07": float((sim >= 0.7).mean()),
            "share_ge_06": float((sim >= 0.6).mean()),
            "median": float(np.median(sim))}


def main():
    e3 = json.loads((REPORTS / "E3_cell_S_audit.json").read_text())
    names = sorted(e3["per_target"])
    res = {}
    for name in names:
        pre, _ = build(name, CUT)
        fps = [morgan_fp(s) for s in pre["smiles"].tolist()]
        valid = [k for k, f in enumerate(fps) if f is not None]
        pre_v = pre.iloc[valid].reset_index(drop=True)
        fps_v = [fps[k] for k in valid]
        tr_a, te_a = seen_cell(pre_v)
        tr_b, te_b = unseen_cell(pre_v)
        labels04 = butina_labels_from_fps(fps_v, len(fps_v), 0.4)
        pre_v["cluster_id"] = labels04
        tr_s, te_s, tc04 = cluster_holdout(pre_v, labels04)
        n_match = e3["per_target"][name]["n_match"]
        tau = e3["per_target"][name]["S2"]["tau"]
        b_median = e3["per_target"][name]["B"]["median_sim"]

        r = {"A": shares(te_a, tr_a.sample(n=min(n_match, len(tr_a)), random_state=SEED)),
             "S": shares(te_s, tr_s.sample(n=min(n_match, len(tr_s)), random_state=SEED)),
             "B": shares(te_b, tr_b.sample(n=min(n_match, len(tr_b)), random_state=SEED))}
        s2 = build_S2(pre_v, tc04, te_s, n_match, b_median)
        sim_s2 = s2["sim_te"]
        r["S2"] = {"share_ge_07": float((sim_s2 >= 0.7).mean()),
                   "share_ge_06": float((sim_s2 >= 0.6).mean()),
                   "median": float(np.median(sim_s2)),
                   "tau_reproduced": s2["tau"], "tau_e3": tau}
        res[name] = r
        print(f"  {name:10} A07={r['A']['share_ge_07']:.2f} S07={r['S']['share_ge_07']:.2f} "
              f"S2_07={r['S2']['share_ge_07']:.2f} B07={r['B']['share_ge_07']:.2f} "
              f"(tau {s2['tau']:.2f} vs {tau:.2f})", flush=True)

    pooled = {c: {k: float(np.mean([res[t][c][k] for t in res]))
                  for k in ("share_ge_07", "share_ge_06", "median")}
              for c in ("A", "S", "S2", "B")}
    tau_ok = all(abs(res[t]["S2"]["tau_reproduced"] - res[t]["S2"]["tau_e3"]) < 1e-9 for t in res)
    (REPORTS / "R2_S_neighbour_shares.json").write_text(
        json.dumps({"pooled": pooled, "per_target": res, "tau_reproduction_exact": tau_ok}, indent=2))
    print("tau reproduction exact:", tau_ok)
    print("pooled:", json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
