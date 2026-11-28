#!/usr/bin/env python
"""Headline figure: neighbour provenance per evaluation cell.

For cells A (seen documents), B (unseen documents, same period) and C
(unseen documents, future): the fraction of test compounds with a CLOSE
training neighbour (max-Tanimoto ECFP4 >= threshold) from their OWN paper vs
from ANOTHER paper.

Provenance is per compound (the test molecule's own publication), not per
test-set publication list: for each test compound, the own-publication score
is the maximum similarity to training compounds that carry the same doc_id,
and the other-publication score is the maximum over all other training
compounds. Shares are equal-weight target means, matching the manuscript;
pooled-compound shares are also written to the JSON for reference.

Cells B and C hold test documents out of training entirely, so their
own-publication fraction is 0 by construction; their other-publication
fraction is the share of test compounds with sim >= threshold from the frozen
AD files.

Thresholds: 0.6 (panel 1) and 0.7 (panel 2).

Output: reports/fig_neighbor_provenance.json plus a copy of the PNG in the
manuscript source folder (_local/manuscript_src), which is not published.

Use --plot-only to redraw the figure from the saved JSON.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import CUT, build, seen_cell  # noqa: E402

THRESHOLDS = [0.6, 0.7]
C_BLUE, C_ORANGE = "#3B6FB6", "#E08A3C"
DOCS = ROOT / "_local" / "manuscript_src"   # manuscript sources, not published


def sim_matrix(q_mat, q_sums, ref_mat, ref_sums, chunk=200):
    ref32 = ref_mat.astype(np.float32)
    out = np.zeros((len(q_mat), len(ref_mat)), dtype=np.float32)
    for i in range(0, len(q_mat), chunk):
        q = q_mat[i:i + chunk].astype(np.float32)
        inter = q @ ref32.T
        denom = q_sums[i:i + chunk, None] + ref_sums[None, :] - inter
        out[i:i + chunk] = inter / np.maximum(denom, 1e-6)
    return out


def main():
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])
    print(f"{len(names)} targets", flush=True)

    # per-target shares, then equal-weight target means
    per = {}
    a_own_all, a_other_all = {t: [] for t in THRESHOLDS}, {t: [] for t in THRESHOLDS}
    b_all, c_all = {t: [] for t in THRESHOLDS}, {t: [] for t in THRESHOLDS}
    a_own_pool, a_other_pool = {t: [] for t in THRESHOLDS}, {t: [] for t in THRESHOLDS}
    b_pool, c_pool = {t: [] for t in THRESHOLDS}, {t: [] for t in THRESHOLDS}

    for i, name in enumerate(names):
        try:
            pre, _ = build(name, CUT)
            tr, te = seen_cell(pre)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        n_train = pm["targets"][name].get("n_train")
        if n_train:
            tr = tr.sample(n=min(n_train, len(tr)), random_state=42)
        te = te.reset_index(drop=True)

        # per-compound provenance in cell A
        qm, qs = fingerprint_matrix(te["smiles"].tolist())
        rm, rs = fingerprint_matrix(tr["smiles"].tolist())
        S = sim_matrix(qm, qs, rm, rs)
        own_mask = te["doc_id"].to_numpy()[:, None] == tr["doc_id"].to_numpy()[None, :]
        s_own = np.where(own_mask, S, -1.0).max(axis=1)
        s_other = np.where(own_mask, -1.0, S).max(axis=1)

        # sanity: frozen cell-A sim should equal max(own, other)
        adf_p = PROCESSED / f"panel_ad_lgbm_{name}_seen_same.csv"
        if adf_p.exists():
            frozen = pd.read_csv(adf_p)["sim"].to_numpy()
            if len(frozen) == len(te):
                diff = float(np.abs(np.maximum(s_own, s_other) - frozen).max())
                if diff > 0.02:
                    print(f"  note {name}: cell-A recomputed max-sim differs "
                          f"from frozen by {diff:.3f} (training-row set differs)")

        # cells B and C: frozen sims; own-publication = 0 by construction
        b_sim = c_sim = None
        pb = PROCESSED / f"panel_ad_lgbm_{name}_unseen_same.csv"
        pc = PROCESSED / f"panel_ad_lgbm_{name}_unseen_future.csv"
        if pb.exists():
            b_sim = pd.read_csv(pb)["sim"].to_numpy()
        if pc.exists():
            c_sim = pd.read_csv(pc)["sim"].to_numpy()

        rec = {"n_A": int(len(te))}
        for thr in THRESHOLDS:
            key = str(thr)
            rec[key] = {
                "A_own": float((s_own >= thr).mean()),
                "A_other": float((s_other >= thr).mean()),
                "B_other": float((b_sim >= thr).mean()) if b_sim is not None else None,
                "C_other": float((c_sim >= thr).mean()) if c_sim is not None else None,
            }
            a_own_all[thr].append(rec[key]["A_own"])
            a_other_all[thr].append(rec[key]["A_other"])
            if b_sim is not None:
                b_all[thr].append(rec[key]["B_other"])
            if c_sim is not None:
                c_all[thr].append(rec[key]["C_other"])
            a_own_pool[thr].extend((s_own >= thr).tolist())
            a_other_pool[thr].extend((s_other >= thr).tolist())
            if b_sim is not None:
                b_pool[thr].extend((b_sim >= thr).tolist())
            if c_sim is not None:
                c_pool[thr].extend((c_sim >= thr).tolist())
        per[name] = rec
        if (i + 1) % 10 == 0:
            print(f"  A: {i+1}/{len(names)}", flush=True)

    res = {"definition": "per-compound own/other publications; equal-weight target means",
           "pooled_definition": "per-compound, pooled over all test compounds",
           "n_targets": len(per), "thresholds": {}}
    for thr in THRESHOLDS:
        res["thresholds"][str(thr)] = {
            "target_mean": {
                "A": {"own_paper": float(np.mean(a_own_all[thr])),
                      "other_paper": float(np.mean(a_other_all[thr]))},
                "B": {"own_paper": 0.0, "other_paper": float(np.mean(b_all[thr]))},
                "C": {"own_paper": 0.0, "other_paper": float(np.mean(c_all[thr]))},
            },
            "pooled": {
                "A": {"own_paper": float(np.mean(a_own_pool[thr])),
                      "other_paper": float(np.mean(a_other_pool[thr]))},
                "B": {"own_paper": 0.0, "other_paper": float(np.mean(b_pool[thr]))},
                "C": {"own_paper": 0.0, "other_paper": float(np.mean(c_pool[thr]))},
            },
        }
    (REPORTS / "fig_neighbor_provenance.json").write_text(json.dumps(res, indent=2))
    plot(res)


def plot(res):
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4), sharey=True)
    cells = ["A", "B", "C"]
    # wrapped so each label stays inside its own column at 9 pt
    cell_labels = ["A\npublications\nseen\n(standard\nvalidation)",
                   "B\npublications\nwithheld\n(same period)",
                   "C\nfuture\npublications"]
    x = np.arange(3)
    w = 0.38
    for ax, thr in zip(axes, THRESHOLDS):
        r = res["thresholds"][str(thr)]["target_mean"]
        own = [100 * r[c]["own_paper"] for c in cells]
        other = [100 * r[c]["other_paper"] for c in cells]
        ax.bar(x - w / 2, own, w, color=C_BLUE, label="same-publication close neighbour")
        ax.bar(x + w / 2, other, w, color=C_ORANGE, label="other-publication close neighbour")
        for xi, (s_, o_) in zip(x, zip(own, other)):
            ax.text(xi - w / 2, s_ + 1.2, f"{s_:.0f}%", ha="center", fontsize=9, color=C_BLUE)
            ax.text(xi + w / 2, o_ + 1.2, f"{o_:.0f}%", ha="center", fontsize=9, color=C_ORANGE)
        ax.set_xticks(x)
        ax.set_xticklabels(cell_labels, fontsize=9, linespacing=1.1)
        ax.set_title(f"close neighbour = max Tanimoto ≥ {thr}", fontsize=10)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test molecules with a\nclose training neighbour (%)")
    fig.suptitle(f"Close training neighbours by evaluation condition ({res['n_targets']} targets)",
                 fontsize=10, y=0.995)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for dest in (REPORTS / "fig_neighbor_provenance.png", DOCS / "fig_neighbor_provenance.png"):
        fig.savefig(dest, dpi=300, bbox_inches="tight")
    print("wrote reports/ and docs/ fig_neighbor_provenance.png")
    for thr in THRESHOLDS:
        r = res["thresholds"][str(thr)]["target_mean"]
        print(f"  thr={thr}: A own/other = {100*r['A']['own_paper']:.0f}/{100*r['A']['other_paper']:.0f}%  "
              f"B other = {100*r['B']['other_paper']:.0f}%  C other = {100*r['C']['other_paper']:.0f}%")

if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        # redraw from the saved JSON without recomputing similarities
        plot(json.loads((REPORTS / "fig_neighbor_provenance.json").read_text()))
    else:
        main()
