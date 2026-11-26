#!/usr/bin/env python
"""Chemical-cluster vs. document holdout: separating series identity from paper identity.

THE QUESTION (from external review):
  When the AD collapses from cell A (scaffold-disjoint, docs overlap) to cell B
  (scaffold-disjoint + docs held out), is the degradation caused by removing
  DOCUMENTS (publication-level information) or by removing CHEMICAL SERIES
  (the chemotype cluster a paper typically contains)?

DESIGN:
  For each target, build a fourth cell alongside the existing three:
    S. scaffold-disjoint + chemical-cluster-held-out, documents NOT held out
  Then compare the AD's AUC across A, S, and B:
    - If S ≈ A  → chemical-cluster holdout costs nothing; the A→B collapse is
      purely document-level (beyond any chemical clustering)
    - If S ≈ B  → the A→B collapse is explained by chemical-cluster removal;
      "document identity" is a proxy for "series identity"
    - If A < S < B → both contribute; the document effect is partly chemical,
      partly publication-specific

  Chemical clusters are Butina clusters (ECFP4, Tanimoto, cutoff 0.4) — a
  standard series-level grouping that is coarser than Murcko scaffolds but
  finer than "the whole document." Holding out clusters removes chemical
  series information while allowing documents to contribute training data
  from *other* clusters.

  Documents are NOT held out in cell S: training rows can come from the same
  documents as test rows, as long as they belong to different chemical clusters.

Output: reports/cluster_vs_doc.json / .md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix, similarity_to_reference  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import (CUT, SEED, VAL_SEED, build, fit_predict,  # noqa: E402
                                    future_cell, seen_cell, unseen_cell)

CLUSTER_CUTOFF = 0.4  # Butina Tanimoto cutoff for chemical-series grouping
RNG = np.random.default_rng(7)
B = 1000


def butina_clusters(smiles: list[str], cutoff: float = CLUSTER_CUTOFF) -> list[int]:
    """Butina-cluster compounds by ECFP4 Tanimoto similarity; return cluster IDs."""
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in smiles]
    fps = []
    valid_idx = []
    for i, m in enumerate(mols):
        if m is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            fps.append(fp)
            valid_idx.append(i)
    if not fps:
        return [0] * len(smiles)
    from rdkit.ML.Cluster import Butina
    n = len(fps)
    # RDKit's Butina.ClusterData reads isDistData as the LOWER triangle, filled
    # row-major -- np.tril_indices(n, -1), i.e. (1,0), (2,0), (2,1), (3,0), ...
    # as its own docstring specifies: "for i in range(nPts): for j in range(i)".
    # Supplying the upper triangle instead attaches every distance to the wrong
    # pair. The resulting clusters are not chemical series: on the first 600
    # unique SMILES of each seen_same cell for BTK, EGFR and ACHE, only 2-32%
    # of pairs at Tanimoto >= 0.7 landed in the same cluster, against 94-97%
    # with this ordering.
    dists = []
    for i in range(n):
        for j in range(i):
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            dists.append(1.0 - sim)
    clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    # map: cluster index -> list of valid_idx members; others get -1
    labels = [-1] * len(smiles)
    for ci, members in enumerate(clusters):
        for m in members:
            labels[valid_idx[m]] = ci
    return labels


def cluster_holdout_cell(pre: pd.DataFrame, frac: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole chemical clusters (Butina, cutoff 0.4), NOT documents.

    Documents can appear in both train and test (as long as the compounds
    belong to different clusters). Scaffolds are additionally removed from
    the test set if they appear in training (same as cell A).
    """
    labels = butina_clusters(pre["smiles"].tolist())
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
    # scaffold-disjointness (same as cell A)
    shared = set(train["scaffold"].dropna()) & set(test["scaffold"].dropna())
    test = test[~test["scaffold"].isin(shared)].copy()
    # verify: documents DO overlap between train and test
    train_docs = set(train["doc_id"].dropna())
    test_docs = set(test["doc_id"].dropna())
    doc_overlap = len(train_docs & test_docs) / max(len(test_docs), 1)
    return train, test, doc_overlap


def auc_for_cell(train: pd.DataFrame, test: pd.DataFrame, n_match: int) -> dict | None:
    """Train, score the AD, return AUC for >1-log errors."""
    if len(test) < 30 or test["doc_id"].nunique() < 3:
        return None
    tr = train.sample(n=min(n_match, len(train)), random_state=SEED)
    pred = fit_predict(tr, test)
    ref_mat, ref_sums = fingerprint_matrix(tr["smiles"].tolist())
    sim = similarity_to_reference(pred["smiles"].tolist(), ref_mat, ref_sums)
    err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
    y = err > 1.0
    if y.sum() < 5 or (~y).sum() < 5:
        return None
    return {"auc": float(roc_auc_score(y, 1.0 - sim)),
            "n_test": int(len(pred)), "n_docs": int(pred["doc_id"].nunique())}


def run_target(name: str) -> dict | None:
    pre, fut = build(name, CUT)
    tr_a, te_a = seen_cell(pre)
    tr_b, te_b = unseen_cell(pre)
    tr_s, te_s, doc_overlap = cluster_holdout_cell(pre)
    n = min(len(tr_a), len(tr_b), len(tr_s), 3000)
    if n < 300:
        return None
    res = {}
    for cell, tr, te in [("A", tr_a, te_a), ("B", tr_b, te_b), ("S", tr_s, te_s)]:
        r = auc_for_cell(tr, te, n)
        if r is None:
            return None
        r["doc_overlap_frac"] = (doc_overlap if cell == "S" else
                                 (len(set(tr_a["doc_id"]) & set(te_a["doc_id"])) / max(len(set(te_a["doc_id"])), 1) if cell == "A" else 0.0))
        res[cell] = r
    res["delta_S_minus_A"] = res["S"]["auc"] - res["A"]["auc"]
    res["delta_B_minus_A"] = res["B"]["auc"] - res["A"]["auc"]
    res["cluster_explains"] = res["delta_B_minus_A"] != 0 and \
        abs(res["delta_S_minus_A"]) >= 0.8 * abs(res["delta_B_minus_A"])
    return res


def main() -> None:
    try:
        primary = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
        names = sorted(primary["targets"])
    except FileNotFoundError:
        print("run document_split_panel.py first")
        return
    print(f"{len(names)} targets", flush=True)

    per, skipped = {}, {}
    for name in names:
        r = run_target(name)
        if r is None:
            skipped[name] = "cell not viable"
            continue
        per[name] = r
        print(f"{name:8} A={r['A']['auc']:.3f}  S(cluster)={r['S']['auc']:.3f}  "
              f"B(doc)={r['B']['auc']:.3f}  S-docs={r['S']['doc_overlap_frac']:.2f}", flush=True)

    if not per:
        print("no viable targets")
        return

    # pooled
    vals = {c: [per[t][c]["auc"] for t in per] for c in ("A", "S", "B")}
    pooled = {c: float(np.mean(v)) for c, v in vals.items()}
    d_sa = float(np.mean([per[t]["delta_S_minus_A"] for t in per]))
    d_ba = float(np.mean([per[t]["delta_B_minus_A"] for t in per]))

    names_list = list(per)
    draws = {k: [] for k in ("S-A", "B-A", "B-S")}
    for _ in range(B):
        pick = [names_list[i] for i in RNG.integers(0, len(names_list), len(names_list))]
        draws["S-A"].append(np.mean([per[t]["S"]["auc"] - per[t]["A"]["auc"] for t in pick]))
        draws["B-A"].append(np.mean([per[t]["B"]["auc"] - per[t]["A"]["auc"] for t in pick]))
        draws["B-S"].append(np.mean([per[t]["B"]["auc"] - per[t]["S"]["auc"] for t in pick]))
    cis = {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in draws.items()}

    out = {"n_targets": len(per), "pooled": pooled, "skipped": skipped,
           "deltas": {"S_minus_A": {"mean": d_sa, "ci": cis["S-A"]},
                       "B_minus_A": {"mean": d_ba, "ci": cis["B-A"]},
                       "B_minus_S": {"mean": d_ba - d_sa, "ci": cis["B-S"]}},
           "per_target": per,
           "cluster_explains_count": sum(1 for t in per if per[t]["cluster_explains"])}
    (REPORTS / "cluster_vs_doc.json").write_text(json.dumps(out, indent=2))

    # interpretation
    frac_explained = abs(d_sa) / abs(d_ba) if d_ba != 0 else float("nan")
    lines = ["# Chemical-cluster vs. document holdout", "",
             f"n = {len(per)} targets (Butina clusters, ECFP4, Tanimoto cutoff {CLUSTER_CUTOFF})", "",
             "| cell | pooled AUC |", "|---|---|"]
    for c in ("A", "S", "B"):
        lines.append(f"| {c} | {pooled[c]:.3f} |")
    lines += ["", f"Δ S−A (cluster-only): {d_sa:+.3f} {cis['S-A']}",
              f"Δ B−A (document-only): {d_ba:+.3f} {cis['B-A']}",
              f"Δ B−S (document beyond cluster): {d_ba - d_sa:+.3f} {cis['B-S']}", "",
              f"Fraction of A→B collapse explained by chemical clusters: {100 * frac_explained:.0f}%",
              f"Targets where cluster holdout explains ≥80% of the doc effect: {out['cluster_explains_count']}/{len(per)}", ""]
    if frac_explained > 0.8:
        lines.append("**Interpretation: chemical-cluster holdout explains most of the A→B degradation.**")
        lines.append("The 'document effect' is largely a 'chemical-series effect': holding out papers")
        lines.append("removes the chemotype cluster those papers contain. Document identity beyond")
        lines.append("chemical-series identity contributes a smaller additional effect.")
    elif frac_explained < 0.3:
        lines.append("**Interpretation: chemical-cluster holdout explains little of the A→B degradation.**")
        lines.append("The 'document effect' is substantially beyond chemical-series identity: something")
        lines.append("about publication provenance (assay context, potency range, lab-specific protocols)")
        lines.append("carries information that chemical clustering does not capture.")
    else:
        lines.append("**Interpretation: both chemical-series and document-level information contribute.**")
        lines.append(f"Chemical clusters explain approximately {100 * frac_explained:.0f}% of the A→B degradation;")
        lines.append("the remainder is document-associated information beyond chemical-series structure.")
    (REPORTS / "cluster_vs_doc.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
