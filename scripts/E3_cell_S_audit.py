#!/usr/bin/env python
"""E3: Cell-S audit and similarity-matched S2 — is the A->B drop chemical
range restriction or document structure?

(a) Max-Tanimoto distributions (median, IQR, share>0.6) for cells A, S, B, C,
    per target and pooled. Clarifies the Butina cutoff convention.
(b) S2: hold out Butina clusters AND drop training candidates with Tanimoto
    similarity >= tau to any test compound, tau tuned per target so S2's
    median test max-sim matches cell B's, while KEEPING same-document overlap.
    Refill to the matched training size.
(c) Compare AD AUC for A, S, S2, B (fresh fits, frozen seeds; A/S/B
    cross-checked against cluster_vs_doc.json). Sensitivity: Butina 0.3/0.5.

PASS (document claim): S2 stays near A's AUC while B drops.
FAIL: S2 drops to B's AUC (effect is similarity range / chemistry).

Output: reports/E3_cell_S_audit.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import REPORTS  # noqa: E402
from document_split_matched import (CUT, SEED, build, fit_predict,  # noqa: E402
                                    future_cell, seen_cell, unseen_cell)

B = 2000
RNG = np.random.default_rng(42)
TRAIN_CAP = 3000  # same as cluster_vs_doc.py


def sim_matrix(q_mat, q_sums, ref_mat, ref_sums, chunk=200):
    """Full query x reference Tanimoto matrix (same math as btkml.ad.max_tanimoto)."""
    ref32 = ref_mat.astype(np.float32)
    out = np.zeros((len(q_mat), len(ref_mat)), dtype=np.float32)
    for i in range(0, len(q_mat), chunk):
        q = q_mat[i:i + chunk].astype(np.float32)
        inter = q @ ref32.T
        denom = q_sums[i:i + chunk, None] + ref_sums[None, :] - inter
        out[i:i + chunk] = inter / np.maximum(denom, 1e-6)
    return out


def max_sim(te_smiles, tr_df):
    ref_mat, ref_sums = fingerprint_matrix(tr_df["smiles"].tolist())
    q_mat, q_sums = fingerprint_matrix(te_smiles)
    return sim_matrix(q_mat, q_sums, ref_mat, ref_sums).max(axis=1)


def morgan_fp(smiles: str):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m else None


def butina_labels_from_fps(fps, n, cutoff):
    """Butina cluster on precomputed fingerprints; identical result to
    cluster_vs_doc.butina_clusters (same distance order), faster via Bulk.
    cutoff is a Tanimoto DISTANCE cutoff."""
    # Lower triangle, row-major: see the note in cluster_vs_doc.butina_clusters.
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    from rdkit.ML.Cluster import Butina
    clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    labels = [-1] * n
    for ci, members in enumerate(clusters):
        for m in members:
            labels[m] = ci
    return labels


def cluster_holdout(pre, labels, frac=0.20):
    """Same logic/seed as cluster_vs_doc.cluster_holdout_cell."""
    pre = pre.copy()
    pre["cluster_id"] = labels
    clusters = pre["cluster_id"].unique().tolist()
    rng = np.random.default_rng(SEED)
    rng.shuffle(clusters)
    target_n = frac * len(pre)
    test_clusters, n = [], 0
    for c in clusters:
        test_clusters.append(c)
        n += int((pre["cluster_id"] == c).sum())
        if n >= target_n:
            break
    train = pre[~pre["cluster_id"].isin(test_clusters)].copy()
    test = pre[pre["cluster_id"].isin(test_clusters)].copy()
    shared = set(train["scaffold"].dropna()) & set(test["scaffold"].dropna())
    test = test[~test["scaffold"].isin(shared)].copy()
    return train, test, test_clusters


def auc_for_cell(train, test, n_match):
    """Train, score AD, return AUC — same procedure as cluster_vs_doc."""
    if len(test) < 30 or test["doc_id"].nunique() < 3:
        return None
    tr = train.sample(n=min(n_match, len(train)), random_state=SEED)
    pred = fit_predict(tr, test)
    sim = max_sim(pred["smiles"].tolist(), tr)
    err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
    y = err > 1.0
    if y.sum() < 5 or (~y).sum() < 5:
        return None
    return {"auc": float(roc_auc_score(y, 1.0 - sim)),
            "n_test": int(len(pred)), "n_docs": int(pred["doc_id"].nunique()),
            "median_sim": float(np.median(sim)),
            "iqr_sim": [float(np.quantile(sim, .25)), float(np.quantile(sim, .75))],
            "share_gt06": float((sim > 0.6).mean()),
            "n_train": int(len(tr))}


def build_S2(pre_v, test_clusters, test, n_match, b_median):
    """Cluster holdout + tau-pruning. Drops candidates with max-sim >= tau to
    any test compound; tau tuned so median test max-sim matches B's. Docs of
    the test set can still contribute training compounds (other clusters,
    dissimilar). Returns final train frame + per-test max-sim array."""
    cand = pre_v[~pre_v["cluster_id"].isin(test_clusters)].copy()
    te_scaff = set(test["scaffold"].dropna())
    cand = cand[~cand["scaffold"].isin(te_scaff)]
    if len(cand) < 100:
        return None
    cand_mat, cand_sums = fingerprint_matrix(cand["smiles"].tolist())
    te_mat, te_sums = fingerprint_matrix(test["smiles"].tolist())
    M = sim_matrix(te_mat, te_sums, cand_mat, cand_sums)  # te x cand
    cand_max = M.max(axis=0)

    def sample_at(tau):
        surv = np.where(cand_max < tau)[0]
        if len(surv) < 50:
            return None
        k = min(n_match, len(surv))
        chosen = np.random.default_rng(SEED).choice(surv, size=k, replace=False)
        sim_te = M[:, chosen].max(axis=1)
        return chosen, float(np.median(sim_te)), sim_te

    lo, hi = 0.30, 1.00
    best = None
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        r = sample_at(mid)
        if r is None:
            lo = mid        # too few candidates survive: the threshold must go UP
            continue
        chosen, med, sim_te = r
        best = (mid, chosen, med, sim_te)
        if med < b_median:
            lo = mid
        else:
            hi = mid
    if best is None:
        return None
    tau, chosen, med, sim_te = best
    if len(chosen) < 300:  # S2 training too small after pruning — not viable
        return None
    tr = cand.iloc[sorted(chosen)].copy()
    tr_docs = set(tr["doc_id"].dropna())
    te_docs = set(test["doc_id"].dropna())
    return {"tau": tau, "median_sim": med, "train": tr, "sim_te": sim_te,
            "doc_overlap_frac": len(tr_docs & te_docs) / max(len(te_docs), 1),
            "n_train": int(len(tr))}


def main():
    t0 = time.time()
    frozen = json.loads((REPORTS / "cluster_vs_doc.json").read_text())
    names = sorted(frozen["per_target"])
    print(f"E3: {len(names)} targets (from cluster_vs_doc)", flush=True)

    per, mismatches = {}, []
    for i, name in enumerate(names):
        try:
            pre, fut = build(name, CUT)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        fps = [morgan_fp(s) for s in pre["smiles"].tolist()]
        valid = [k for k, f in enumerate(fps) if f is not None]
        pre_v = pre.iloc[valid].reset_index(drop=True)
        fps_v = [fps[k] for k in valid]

        tr_a, te_a = seen_cell(pre_v)
        tr_b, te_b = unseen_cell(pre_v)
        tr_c, te_c = future_cell(pre_v, fut)

        labels04 = butina_labels_from_fps(fps_v, len(fps_v), 0.4)
        pre_v["cluster_id"] = labels04
        tr_s, te_s, tc04 = cluster_holdout(pre_v, labels04)
        n_match = min(len(tr_a), len(tr_b), len(tr_s), TRAIN_CAP)
        if n_match < 300:
            print(f"  skip {name}: n_match={n_match}", flush=True)
            continue

        r = {"n_match": int(n_match)}
        ok = True
        for cell, tr, te in [("A", tr_a, te_a), ("B", tr_b, te_b), ("S", tr_s, te_s)]:
            res = auc_for_cell(tr, te, n_match)
            if res is None:
                ok = False
                break
            r[cell] = res
        if not ok:
            print(f"  skip {name}: cell not viable", flush=True)
            continue

        # cell C: distribution only (vs full pre-period training)
        sim_c = max_sim(te_c["smiles"].tolist(), tr_c)
        r["C"] = {"median_sim": float(np.median(sim_c)),
                  "iqr_sim": [float(np.quantile(sim_c, .25)), float(np.quantile(sim_c, .75))],
                  "share_gt06": float((sim_c > 0.6).mean()), "n_test": int(len(te_c))}

        # ---- S2 ----
        s2 = build_S2(pre_v, tc04, te_s, n_match, r["B"]["median_sim"])
        if s2 is None:
            print(f"  skip {name}: S2 not viable", flush=True)
            continue
        pred = fit_predict(s2["train"], te_s)
        err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
        y = err > 1.0
        if y.sum() < 5 or (~y).sum() < 5:
            print(f"  skip {name}: S2 AUC not viable", flush=True)
            continue
        r["S2"] = {"auc": float(roc_auc_score(y, 1.0 - s2["sim_te"])),
                   "n_test": int(len(pred)), "n_docs": int(pred["doc_id"].nunique()),
                   "median_sim": s2["median_sim"], "tau": s2["tau"],
                   "doc_overlap_frac": s2["doc_overlap_frac"],
                   "iqr_sim": [float(np.quantile(s2["sim_te"], .25)),
                               float(np.quantile(s2["sim_te"], .75))],
                   "share_gt06": float((s2["sim_te"] > 0.6).mean()),
                   "n_train": s2["n_train"]}

        # ---- Butina sensitivity 0.3 / 0.5 ----
        for cut_ in (0.3, 0.5):
            lab = butina_labels_from_fps(fps_v, len(fps_v), cut_)
            tr_x, te_x, _ = cluster_holdout(pre_v, lab)
            r[f"S@{cut_}"] = auc_for_cell(
                tr_x, te_x, min(len(tr_a), len(tr_b), len(tr_x), TRAIN_CAP))

        # consistency vs frozen cluster_vs_doc
        for cell in ("A", "S", "B"):
            fz = frozen["per_target"][name][cell]["auc"]
            if abs(fz - r[cell]["auc"]) > 1e-6:
                mismatches.append((name, cell, fz, r[cell]["auc"]))

        per[name] = r
        print(f"  {name:10} A={r['A']['auc']:.3f} S={r['S']['auc']:.3f} "
              f"S2={r['S2']['auc']:.3f} (tau={s2['tau']:.2f}, med={s2['median_sim']:.3f}, "
              f"docov={s2['doc_overlap_frac']:.2f}) B={r['B']['auc']:.3f}", flush=True)

    names_ok = list(per)
    print(f"\n viable targets: {len(names_ok)}; frozen mismatches: {len(mismatches)}")
    for m in mismatches:
        print(f"   mismatch {m}")

    def pool(cell):
        return float(np.mean([per[t][cell]["auc"] for t in names_ok if per[t].get(cell)]))

    pooled = {c: pool(c) for c in ("A", "S", "S2", "B") if per[names_ok[0]].get(c)}
    pooled["S@0.3"] = pool("S@0.3")
    pooled["S@0.5"] = pool("S@0.5")

    deltas = {}
    for hi_, lo_ in [("S2", "A"), ("B", "A"), ("S2", "B"), ("S", "A")]:
        k = f"{hi_}-{lo_}"
        d = np.array([per[t][hi_]["auc"] - per[t][lo_]["auc"] for t in names_ok
                      if per[t].get(hi_) and per[t].get(lo_)])
        draws = [float(np.mean(d[RNG.integers(0, len(d), len(d))])) for _ in range(B)]
        deltas[k] = {"mean": float(np.mean(d)),
                     "ci": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]}

    a, b_, s2 = pooled["A"], pooled["B"], pooled["S2"]
    gap = a - b_
    s2_drop_frac = (a - s2) / gap if gap != 0 else float("nan")

    if abs(a - s2) < 0.5 * abs(gap) and deltas["B-A"]["ci"][1] < 0:
        verdict = "PASS"
    elif (a - s2) >= 0.7 * gap:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"

    out = {"n_targets": len(names_ok), "pooled": pooled, "deltas": deltas,
           "s2_drop_fraction_of_AB": float(s2_drop_frac),
           "frozen_consistency_mismatches": mismatches,
           "verdict": verdict, "per_target": per,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E3_cell_S_audit.json").write_text(json.dumps(out, indent=2))

    lines = ["# E3: Cell-S audit and similarity-matched S2", "",
             f"n = {len(names_ok)} targets, fresh fits with frozen seeds "
             f"(A/S/B cross-checked against cluster_vs_doc.json: "
             f"{len(mismatches)} mismatches). 2,000-draw target bootstrap.", "",
             "**Cutoff convention**: the Butina 0.4 parameter is a Tanimoto "
             "*distance* cutoff (cluster membership at distance <= 0.4, i.e. "
             "similarity >= 0.6). It is NOT a similarity cutoff of 0.4.", "",
             "## (c) AD AUC by cell", "", "| cell | pooled AUC |", "|---|---|"]
    for c, v in pooled.items():
        lines.append(f"| {c} | {v:.3f} |")
    lines += ["", "## Deltas", "", "| contrast | mean | 95% CI |", "|---|---|---|"]
    for k, v in deltas.items():
        lines.append(f"| {k} | {v['mean']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] |")
    lines += ["", f"S2 drops {100 * s2_drop_frac:.0f}% of the A→B gap.", "",
              "## (a) Max-Tanimoto distributions (mean over targets)", "",
              "| cell | median sim | mean IQR | share > 0.6 |", "|---|---|---|---|"]
    for cell in ("A", "S", "S2", "B", "C"):
        if not per[names_ok[0]].get(cell): continue
        meds = np.mean([per[t][cell]["median_sim"] for t in names_ok
                        if per[t].get(cell) and per[t][cell].get("iqr_sim")])
        iq = np.mean([per[t][cell]["iqr_sim"] for t in names_ok
                      if per[t].get(cell) and per[t][cell].get("iqr_sim")], axis=0)
        sh = np.mean([per[t][cell]["share_gt06"] for t in names_ok
                      if per[t].get(cell) and per[t][cell].get("share_gt06") is not None])
        lines.append(f"| {cell} | {meds:.3f} | [{iq[0]:.3f}, {iq[1]:.3f}] | {sh:.3f} |")
    lines += ["", "## (b) S2 construction", "",
              "Per target, tau tuned by bisection so the median test max-similarity "
              "of S2's training matches cell B's; same-document overlap preserved "
              "(per-target `doc_overlap_frac` in JSON); training refilled to the "
              "matched size n_match from dissimilar survivors.", "",
              f"**Verdict: {verdict}**", "",
              "PASS = S2 stays near A's AUC while B drops (document claim). "
              "FAIL = S2 drops to B's AUC (similarity-range/chemistry claim)."]
    (REPORTS / "E3_cell_S_audit.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote reports/E3_cell_S_audit.md ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
