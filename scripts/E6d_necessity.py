#!/usr/bin/env python
"""E6d: Necessity test — is document-level label structure NECESSARY for the
cell-A AD signal?

E6c showed SUFFICIENCY: adding document-level offsets at the measured
inter-document noise SD regenerates the full cell-A AUC. But E6b showed the
signal also survives cross-document median labels — so noise may not be
NECESSARY. This experiment tests the necessity side directly.

DESIGN (fixed before running): in cell A, subtract each document's TRAINING-
side mean label from all of that document's compounds (train and test). This
removes ALL document-level label structure — both inter-lab offset noise AND
genuine document-level potency level (e.g. a paper that only reports weak
inhibitors). Refit the model on centered labels, recompute the AD AUC on the
centered test labels (err > 1 log), and the same/other split.

  If the AUC collapses toward 0.5   -> document-level label structure is
                                       necessary; the noise account is
                                       strengthened (with the caveat that
                                       genuine doc-level potency also counts).
  If the AUC retains most of the raw
   margin                          -> label structure is NOT necessary; the
                                       signal is carried by same-paper
                                       chemical coverage (E3/E5 account).

Pre-set thresholds on retention = (AUC_centered − 0.5)/(AUC_raw − 0.5):
  < 0.4  -> necessary;  > 0.7 -> not necessary;  else partial.

39 targets, one deterministic fit each. Output: reports/E6d_necessity.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import CUT, SEED, build, fit_predict, seen_cell  # noqa: E402


def sim_matrix(q_mat, q_sums, ref_mat, ref_sums, chunk=200):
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


def main():
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])
    print(f"E6d: {len(names)} targets", flush=True)

    per = {}
    for i, name in enumerate(names):
        try:
            pre, _ = build(name, CUT)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        tr, te = seen_cell(pre)
        if len(te) < 50:
            continue
        # frozen raw reference
        adf_p = PROCESSED / f"panel_ad_lgbm_{name}_seen_same.csv"
        if not adf_p.exists():
            continue
        adf = pd.read_csv(adf_p)
        y_raw = (adf["err"] > 1.0).to_numpy()
        s_raw = 1.0 - adf["sim"].to_numpy()
        if len(adf) != len(te) or y_raw.sum() < 5 or (~y_raw).sum() < 5:
            continue
        auc_raw = float(roc_auc_score(y_raw, s_raw))

        # ---- centered labels: subtract each document's TRAINING-side mean ----
        doc_mean = tr.groupby("doc_id")["pchembl"].mean()
        tr_c = tr.copy()
        tr_c["pchembl"] = tr_c["pchembl"] - tr_c["doc_id"].map(doc_mean).fillna(0.0)
        te_c = te.copy()
        te_c["pchembl"] = te_c["pchembl"] - te_c["doc_id"].map(doc_mean).fillna(0.0)
        # how many test docs actually got centered (have training compounds)?
        centered_frac = float(te["doc_id"].map(doc_mean).notna().mean())

        pred = fit_predict(tr_c, te_c)
        err_c = np.abs(pred["pred"].to_numpy() - te_c["pchembl"].to_numpy())
        y_c = err_c > 1.0
        if y_c.sum() < 5 or (~y_c).sum() < 5:
            print(f"  skip {name}: centered labels not viable", flush=True)
            continue
        sim = max_sim(te["smiles"].tolist(), tr_c)
        auc_c = float(roc_auc_score(y_c, 1.0 - sim))

        # same/other split under centering
        te_docs = set(te["doc_id"].dropna())
        tr_same = tr_c[tr_c["doc_id"].isin(te_docs)]
        tr_other = tr_c[~tr_c["doc_id"].isin(te_docs)]
        auc_same = auc_other = None
        if len(tr_same) > 10:
            ss = max_sim(te["smiles"].tolist(), tr_same)
            if y_c.sum() >= 5 and (~y_c).sum() >= 5:
                auc_same = float(roc_auc_score(y_c, 1.0 - ss))
        if len(tr_other) > 10:
            so = max_sim(te["smiles"].tolist(), tr_other)
            if y_c.sum() >= 5 and (~y_c).sum() >= 5:
                auc_other = float(roc_auc_score(y_c, 1.0 - so))

        per[name] = {"auc_raw": auc_raw, "auc_centered": auc_c,
                     "auc_same_centered": auc_same, "auc_other_centered": auc_other,
                     "centered_frac_of_test": centered_frac,
                     "prev_centered": float(y_c.mean()), "prev_raw": float(y_raw.mean())}
        print(f"  {name:10} raw={auc_raw:.3f} centered={auc_c:.3f} "
              f"(same={auc_same if auc_same else float('nan'):.3f}, "
              f"other={auc_other if auc_other else float('nan'):.3f})", flush=True)
        if (i + 1) % 8 == 0:
            print(f"  -- {i+1}/{len(names)} ({time.time()-t0:.0f}s)", flush=True)

    names_ok = [t for t in per]
    pooled = {k: float(np.mean([per[t][k] for t in names_ok if per[t][k] is not None]))
              for k in ("auc_raw", "auc_centered", "auc_same_centered",
                        "auc_other_centered", "prev_centered", "prev_raw")}
    retention = (pooled["auc_centered"] - 0.5) / (pooled["auc_raw"] - 0.5) \
        if pooled["auc_raw"] != 0.5 else float("nan")

    if retention < 0.4:
        verdict = ("NECESSARY — centering labels by document collapses the AD signal "
                   f"(retention {100*retention:.0f}% of the raw margin). Document-level "
                   "label structure (inter-lab offsets and/or genuine document-level "
                   "potency level) is required for the cell-A signal.")
    elif retention > 0.7:
        verdict = ("NOT NECESSARY — the AD signal survives removal of document-level "
                   f"label structure (retention {100*retention:.0f}%). The cell-A "
                   "signal is carried by same-paper chemical coverage, not by "
                   "document-level label offsets; E6c's offsets are sufficient but "
                   "not necessary.")
    else:
        verdict = (f"PARTIAL — retention {100*retention:.0f}% of the raw margin; both "
                   "document-level label structure and same-paper chemical coverage "
                   "contribute.")

    out = {"n_targets": len(names_ok), "pooled": pooled,
           "retention_of_margin": float(retention), "per_target": per,
           "verdict": verdict,
           "caveat": "centering removes BOTH inter-lab offset noise and genuine "
                     "document-level potency structure; 'necessary' therefore refers "
                     "to document-level label structure in general, not to noise "
                     "alone. Test-doc means are taken from the TRAINING side only "
                     "(no test-side information).",
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E6d_necessity.json").write_text(json.dumps(out, indent=2))

    L = ["# E6d: Necessity test — document-centered labels in cell A", "",
         f"n = {len(names_ok)} targets; one deterministic fit each; document means "
         "computed from the TRAINING side only. " + out["caveat"], "",
         "| statistic | pooled value |", "|---|---|",
         f"| raw cell-A AUC | {pooled['auc_raw']:.3f} |",
         f"| document-centered AUC | {pooled['auc_centered']:.3f} |",
         f"| same-doc AD AUC (centered) | {pooled['auc_same_centered']:.3f} |",
         f"| other-doc AD AUC (centered) | {pooled['auc_other_centered']:.3f} |",
         f"| error prevalence raw / centered | {pooled['prev_raw']:.3f} / {pooled['prev_centered']:.3f} |",
         "", f"Retention of the above-chance margin: **{100*retention:.0f}%** "
         f"({pooled['auc_centered']:.3f} vs raw {pooled['auc_raw']:.3f}).", "",
         f"**Verdict: {verdict}**", "",
         "Pre-set thresholds: < 40% retention = necessary; > 70% = not necessary; "
         "between = partial. Together with E6c (sufficiency) and E6b (cross-document "
         "labels), this fixes the status of the label-noise account: sufficient "
         "(E6c), and necessary or not per this experiment."]
    (REPORTS / "E6d_necessity.md").write_text("\n".join(L) + "\n")
    print(f"\nwrote reports/E6d_necessity.md ({time.time()-t0:.0f}s)")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
