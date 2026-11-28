#!/usr/bin/env python
"""R31: what the removal tests also remove, and why the swap drops targets.

Two counts that the saved results do not hold. It fits no model and computes no
score.

  1. For the targets of E3, the share of test publications that keep at least
     one molecule in the training rows, in conditions A, S, S2 and B. A, S and B
     use E3's matched training sample. S2 is rebuilt with E3's own build_S2 and
     must reproduce the saved doc_overlap_frac. The same share of test molecules
     (publication still present in training) is also recorded.
  2. For every panel target, the two training pools of the publication-level
     swap (E2b), to show which size rule excluded it. The targets that pass both
     rules must be exactly the targets E2b saved.

Added after the draft text claimed that publications stay in training.

Writes reports/R31_removal_test_counts.json. Run it on a COPY of the
repository: build() rewrites data/interim/standardized_cache.json.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS  # noqa: E402
from document_split_matched import CUT, SEED, build, seen_cell, unseen_cell  # noqa: E402
from E3_cell_S_audit import (butina_labels_from_fps, build_S2,  # noqa: E402
                             cluster_holdout, morgan_fp)


def swap_limits() -> tuple[int, int]:
    """The two minimum pool sizes, read from the line E2b runs."""
    text = (ROOT / "scripts" / "E2b_similarity_swap_full.py").read_text()
    found = re.findall(r"if len\(other_tr\) < (\d+) or len\(same_tr\) < (\d+):", text)
    if len(found) != 1:
        raise SystemExit("E2b pool rule not found exactly once")
    return int(found[0][0]), int(found[0][1])


def main() -> None:
    e3 = json.loads((REPORTS / "E3_cell_S_audit.json").read_text())["per_target"]
    e2 = json.loads((REPORTS / "E2b_similarity_swap_full.json").read_text())["per_target"]
    panel = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
    min_other, min_same = swap_limits()
    publications, molecules, swap = {}, {}, {}
    for t in panel:
        pre, _ = build(t, CUT)
        train, test = seen_cell(pre)
        test_docs = set(test["doc_id"].dropna())
        same = train[train["doc_id"].isin(test_docs)]
        other = train[~train["doc_id"].isin(test_docs)]
        other = other[~other["inchikey"].isin(set(test["inchikey"].dropna()))
                      & ~other["scaffold"].isin(set(test["scaffold"].dropna()))]
        swap[t] = {"n_other": int(len(other)), "n_same": int(len(same))}
        if t not in e3:
            continue
        fps = [morgan_fp(s) for s in pre["smiles"].tolist()]
        valid = [i for i, f in enumerate(fps) if f is not None]
        pre_v = pre.iloc[valid].reset_index(drop=True)
        fps_v = [fps[i] for i in valid]
        size = int(e3[t]["n_match"])
        labels = butina_labels_from_fps(fps_v, len(fps_v), 0.4)
        pre_v["cluster_id"] = labels
        s_train, s_test, test_clusters = cluster_holdout(pre_v, labels)
        pre_a = pre_v.drop(columns=["cluster_id"])
        cells = {"A": seen_cell(pre_a), "S": (s_train, s_test), "B": unseen_cell(pre_a)}
        publications[t], molecules[t] = {}, {}
        for name, (tr, te) in cells.items():
            if name == "S" and len(te) != e3[t]["S"]["n_test"]:
                raise SystemExit(f"{t}: S test size {len(te)} != saved")
            docs = set(tr.sample(n=min(size, len(tr)), random_state=SEED)["doc_id"])
            publications[t][name] = len(set(te["doc_id"]) & docs) / te["doc_id"].nunique()
            molecules[t][name] = float(te["doc_id"].isin(docs).mean())
        s2 = build_S2(pre_v, test_clusters, s_test, size, float(e3[t]["B"]["median_sim"]))
        saved = e3[t]["S2"]["doc_overlap_frac"]
        if abs(s2["doc_overlap_frac"] - saved) > 1e-9:
            raise SystemExit(f"{t}: S2 publication share does not reproduce")
        publications[t]["S2"] = float(saved)

    passing = sorted(t for t, v in swap.items()
                     if v["n_other"] >= min_other and v["n_same"] >= min_same)
    if passing != sorted(e2):
        raise SystemExit("the pool rules do not reproduce the saved swap targets")
    left_out = [t for t in panel if t not in e2]
    summary = {
        "publications_kept": {c: float(np.mean([v[c] for v in publications.values()]))
                              for c in ("A", "S", "S2", "B")},
        "molecules_with_publication_kept": {
            c: float(np.mean([v[c] for v in molecules.values()])) for c in ("A", "S", "B")},
        "swap": {"n_kept": len(passing), "n_left_out": len(left_out),
                 "n_left_out_other_pool_small": sum(swap[t]["n_other"] < min_other for t in left_out),
                 "n_left_out_same_pool_small": sum(swap[t]["n_same"] < min_same for t in left_out)}}
    out = {"n_targets_removal": len(publications), "min_other": min_other,
           "min_same": min_same, "summary": summary, "publications_kept": publications,
           "molecules_with_publication_kept": molecules, "swap_pools": swap}
    (REPORTS / "R31_removal_test_counts.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
