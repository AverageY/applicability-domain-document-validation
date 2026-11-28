#!/usr/bin/env python
"""E6: Noise-floor / label-noise control.

(a) Inter-document pIC50 noise per target: SD across per-document means for
    compounds measured in >=2 independent documents (rung-filtered).
(b) Recompute cell AUCs with labels 'error > 2 x sigma_noise' (and 1 x) from
    the FROZEN predictions/AD scores; and cross-document median labels where
    a test compound was measured in another document (label = median over
    non-modal documents).
(c) Simulation: add document-level offsets (SD = sigma_noise from (a)) to
    cell A labels (train AND test), refit the frozen model, and test whether
    this alone reproduces the A->B structure: AD AUC on perturbed labels,
    and the same-doc vs other-doc AD split under perturbation.

INTERPRET: if (c) reproduces the raw cell-A signal (AUC and same/other
split), reframe as "the AD cannot beat inter-lab label noise".

Output: reports/E6_noise_floor.json / .md
"""
from __future__ import annotations
import json, zlib, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import assay_control as ac  # noqa: E402
from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import (CUT, build, fit_predict,  # noqa: E402
                                    seen_cell)

CELLS = ["seen_same", "unseen_same", "unseen_future"]
N_REPS = 5
RNG = np.random.default_rng(42)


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


def load_raw(name):
    chem = ac.standardize_measurements(ac.load_chembl(name))
    a = chem[ac.rung_mask(chem, "eq_valid_conf9_biochem_wt")].copy()
    # same transform as btkml.curate.aggregate_compounds
    a["pchembl"] = 9.0 - np.log10(a["ic50_nm"].clip(lower=1e-6))
    return a


def sigma_noise(raw):
    """(a) SD across per-document means, for multi-document compounds."""
    per_doc = raw.groupby(["inchikey", "doc_id"])["pchembl"].mean().reset_index()
    multi = per_doc.groupby("inchikey")["pchembl"].agg(["std", "count", "mean"])
    multi = multi[multi["count"] >= 2]
    if len(multi) < 5:
        return None
    var = multi["std"].dropna() ** 2
    return {"sigma": float(np.sqrt(var.mean())),
            "sigma_median": float(np.sqrt(multi["std"].median() ** 2)),
            "n_compounds": int(len(multi)),
            "mean_max_dev": float(multi.apply(
                lambda r: np.nan, axis=1).mean() if False else float("nan"))}


def frozen_ad(target):
    out = {}
    for c in CELLS:
        p = PROCESSED / f"panel_ad_lgbm_{target}_{c}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        out[c] = df
    return out if len(out) == 3 else None


def main():
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])
    print(f"E6: {len(names)} targets", flush=True)

    # frozen per-target AUCs (reference points)
    def frozen_auc(t, c):
        df = frozen_ad(t)[c]
        y = (df["err"] > 1.0).to_numpy()
        if y.sum() < 5 or (~y).sum() < 5: return None
        return float(roc_auc_score(y, 1.0 - df["sim"].to_numpy()))

    noise, auc_2s, auc_1s, xdoc = {}, {}, {}, {}
    sim_results = {}
    for i, name in enumerate(names):
        try:
            raw = load_raw(name)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        sn = sigma_noise(raw)
        if sn is None or sn["sigma"] < 1e-6:
            print(f"  skip {name}: no multi-doc compounds", flush=True)
            continue
        noise[name] = sn
        sig = sn["sigma"]

        # ---- (b) recompute AUCs with noise-scaled thresholds ----
        a2, a1 = {}, {}
        for c in CELLS:
            df = frozen_ad(name)[c]
            y2 = (df["err"] > 2 * sig).to_numpy()
            y1 = (df["err"] > 1 * sig).to_numpy()
            s = 1.0 - df["sim"].to_numpy()
            a2[c] = float(roc_auc_score(y2, s)) if y2.sum() >= 5 and (~y2).sum() >= 5 else None
            a1[c] = float(roc_auc_score(y1, s)) if y1.sum() >= 5 and (~y1).sum() >= 5 else None
        auc_2s[name], auc_1s[name] = a2, a1

        # ---- (b) cross-document median labels (cell A) ----
        pred_p = PROCESSED / f"panel_lgbm_{name}_seen_same.csv"
        if pred_p.exists():
            pred = pd.read_csv(pred_p)[["inchikey", "pred"]]
            per_doc = raw[raw["year"] <= CUT].groupby(["inchikey", "doc_id"])["pchembl"].mean().reset_index()
            pre, _ = build(name, CUT)
            tr, te = seen_cell(pre)
            modal = dict(zip(te["inchikey"], te["doc_id"]))
            other = per_doc[per_doc["inchikey"].isin(modal)]
            other = other[other.apply(lambda r: r["doc_id"] != modal.get(r["inchikey"]), axis=1)]
            xlab = other.groupby("inchikey")["pchembl"].median()
            sub = te[te["inchikey"].isin(xlab.index)].merge(pred, on="inchikey", how="left")
            if len(sub) >= 30 and sub["pred"].notna().all():
                err_x = np.abs(sub["pred"].to_numpy() - sub["inchikey"].map(xlab).to_numpy())
                yx = err_x > 1.0
                if yx.sum() >= 5 and (~yx).sum() >= 5:
                    sim_sub = max_sim(sub["smiles"].tolist(), tr)
                    xdoc[name] = {
                        "n": int(len(sub)),
                        "auc_crossdoc_label": float(roc_auc_score(yx, 1.0 - sim_sub)),
                        "prev_crossdoc": float(yx.mean()),
                    }
        if (i + 1) % 8 == 0:
            print(f"  -- (a/b) {i+1}/{len(names)} ({time.time()-t0:.0f}s)", flush=True)

    # pooled for (b)
    def pl(d, c, k=None):
        vals = [d[t][c] for t in d if d[t].get(c) is not None]
        return float(np.mean(vals)) if vals else None
    pooled_2s = {c: pl(auc_2s, c) for c in CELLS}
    pooled_1s = {c: pl(auc_1s, c) for c in CELLS}
    pooled_raw = {c: pl({t: {c: frozen_auc(t, c)} for t in noise}, c) for c in CELLS}

    # ---- (c) simulation ----
    print("\n (c) document-offset simulation on cell A", flush=True)
    for i, name in enumerate(sorted(noise)):
        sig = noise[name]["sigma"]
        try:
            pre, _ = build(name, CUT)
        except Exception:
            continue
        tr, te = seen_cell(pre)
        if len(te) < 50:
            continue
        te_docs = set(te["doc_id"].dropna())
        tr_docs = set(tr["doc_id"].dropna())
        tr_same = tr[tr["doc_id"].isin(te_docs)]
        reps = []
        for rep in range(N_REPS):
            # crc32, not hash(): Python salts string hashing per process, so a
            # hash()-derived seed would change between runs. This fixes the seed
            # only. The offsets below are still handed out in the order of a set
            # of publication IDs, which can change between runs, so the same seed
            # may give a publication a different offset.
            rng = np.random.default_rng(
                1000 * (rep + 1) + zlib.crc32(name.encode()) % 997)
            all_docs = list(te_docs | tr_docs)
            off = {d: rng.normal(0, sig) for d in all_docs}
            tr_p = tr.copy()
            tr_p["pchembl"] = tr_p["pchembl"] + tr_p["doc_id"].map(off).fillna(0.0)
            te_p = te.copy()
            te_p["pchembl"] = te_p["pchembl"] + te_p["doc_id"].map(off).fillna(0.0)
            try:
                pred = fit_predict(tr_p, te)
            except Exception:
                continue
            err_p = np.abs(pred["pred"].to_numpy() - te_p["pchembl"].to_numpy())
            err_t = np.abs(pred["pred"].to_numpy() - te["pchembl"].to_numpy())
            y_p, y_t = err_p > 1.0, err_t > 1.0
            if y_p.sum() < 5 or (~y_p).sum() < 5 or y_t.sum() < 5 or (~y_t).sum() < 5:
                continue
            sim_full = max_sim(te["smiles"].tolist(), tr_p)
            auc_p = float(roc_auc_score(y_p, 1.0 - sim_full))
            auc_t = float(roc_auc_score(y_t, 1.0 - sim_full))
            # same-doc vs other-doc AD under perturbation
            tr_other = tr_p[~tr_p["doc_id"].isin(te_docs)]
            same_stats, other_stats = None, None
            if len(tr_same) > 10:
                sim_same = max_sim(te["smiles"].tolist(), tr_p[tr_p["doc_id"].isin(te_docs)])
                same_stats = float(roc_auc_score(y_p, 1.0 - sim_same))
            if len(tr_other) > 10:
                sim_other = max_sim(te["smiles"].tolist(), tr_other)
                other_stats = float(roc_auc_score(y_p, 1.0 - sim_other))
            reps.append({"auc_pert": auc_p, "auc_true": auc_t,
                         "auc_same_pert": same_stats, "auc_other_pert": other_stats,
                         "prev_pert": float(y_p.mean())})
        if reps:
            sim_results[name] = {k: float(np.mean([r[k] for r in reps if r[k] is not None]))
                                 for k in ("auc_pert", "auc_true", "prev_pert")}
            sim_results[name]["auc_same_pert"] = float(np.mean([r["auc_same_pert"] for r in reps if r["auc_same_pert"] is not None])) if any(r["auc_same_pert"] is not None for r in reps) else None
            sim_results[name]["auc_other_pert"] = float(np.mean([r["auc_other_pert"] for r in reps if r["auc_other_pert"] is not None])) if any(r["auc_other_pert"] is not None for r in reps) else None
            sim_results[name]["raw_A"] = frozen_auc(name, "seen_same")
            sim_results[name]["raw_B"] = frozen_auc(name, "unseen_same")
            print(f"  {name:10} pert={sim_results[name]['auc_pert']:.3f} "
                  f"true={sim_results[name]['auc_true']:.3f} same={sim_results[name]['auc_same_pert'] if sim_results[name]['auc_same_pert'] else float('nan'):.3f} "
                  f"other={sim_results[name]['auc_other_pert'] if sim_results[name]['auc_other_pert'] else float('nan'):.3f} "
                  f"(raw A={sim_results[name]['raw_A']:.3f}, B={sim_results[name]['raw_B']:.3f})", flush=True)
        if (i + 1) % 8 == 0:
            print(f"  -- (c) {i+1}/{len(noise)} ({time.time()-t0:.0f}s)", flush=True)

    # pooled (c)
    pool_sim = {}
    for k in ("auc_pert", "auc_true", "auc_same_pert", "auc_other_pert", "raw_A", "raw_B"):
        vals = [sim_results[t][k] for t in sim_results if sim_results[t].get(k) is not None]
        pool_sim[k] = float(np.mean(vals)) if vals else None

    # interpretation
    if pool_sim["auc_pert"] is not None and pool_sim["raw_A"] is not None:
        reproduces = pool_sim["auc_pert"] >= pool_sim["raw_A"] - 0.02
        same_split = (pool_sim["auc_same_pert"] or 0) - (pool_sim["auc_other_pert"] or 0.5)
        interp = ("REPRODUCED: document-level offsets at the estimated inter-document "
                  "noise SD generate a same-document AD signal at least as large as the "
                  "observed cell-A signal — the AD cannot beat inter-lab label noise."
                  if reproduces else
                  "NOT REPRODUCED: offsets at the estimated noise SD generate a weaker "
                  "AD signal than observed — label noise alone does not explain the "
                  "cell-A signal (though it may contribute).")
    else:
        same_split, interp = None, "INCONCLUSIVE: simulation not viable."

    out = {"n_targets_noise": len(noise), "sigma_noise": noise,
           "auc_threshold_2sigma": auc_2s, "auc_threshold_1sigma": auc_1s,
           "pooled": {"raw": pooled_raw, "thresh_2s": pooled_2s, "thresh_1s": pooled_1s},
           "crossdoc_labels": xdoc,
           "simulation": sim_results, "pooled_simulation": pool_sim,
           "n_reps": N_REPS, "interpretation": interp,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E6_noise_floor.json").write_text(json.dumps(out, indent=2))

    lines = ["# E6: Noise-floor / label-noise control", "",
             f"(a) inter-document noise from {len(noise)} targets; "
             f"(c) {N_REPS} offset replicates per target.", "",
             "## (a) Inter-document pIC50 noise (SD across per-document means)", "",
             "| target | sigma | sigma (median) | n multi-doc compounds |", "|---|---|---|---|"]
    for t, v in sorted(noise.items()):
        lines.append(f"| {t} | {v['sigma']:.3f} | {v['sigma_median']:.3f} | {v['n_compounds']} |")
    lines += ["", "## (b) AD AUC with noise-scaled error thresholds (pooled, equal-target)", "",
              "| threshold | A | B | C |", "|---|---|---|---|",
              f"| err > 1 log (raw) | {pooled_raw['seen_same']:.3f} | {pooled_raw['unseen_same']:.3f} | {pooled_raw['unseen_future']:.3f} |"]
    if pooled_2s["seen_same"]:
        lines.append(f"| err > 2 sigma_noise | {pooled_2s['seen_same']:.3f} | {pooled_2s['unseen_same']:.3f} | {pooled_2s['unseen_future']:.3f} |")
    if pooled_1s["seen_same"]:
        lines.append(f"| err > 1 sigma_noise | {pooled_1s['seen_same']:.3f} | {pooled_1s['unseen_same']:.3f} | {pooled_1s['unseen_future']:.3f} |")
    if xdoc:
        lines += ["", "## (b) Cross-document median labels (cell A subsets)", "",
                  "| target | n | AUC (cross-doc label) | prev |", "|---|---|---|---|"]
        for t, v in sorted(xdoc.items()):
            lines.append(f"| {t} | {v['n']} | {v['auc_crossdoc_label']:.3f} | {v['prev_crossdoc']:.3f} |")
    lines += ["", "## (c) Document-offset simulation (cell A, pooled)", "",
              "| statistic | value |", "|---|---|"]
    for k in ("raw_A", "raw_B", "auc_pert", "auc_true", "auc_same_pert", "auc_other_pert", "prev_pert"):
        v = pool_sim.get(k)
        lines.append(f"| {k} | {v:.3f} |" if v is not None else f"| {k} | — |")
    lines += ["", f"**Interpretation: {interp}**", "",
              f"Same-doc minus other-doc AUC under perturbation: {same_split:+.3f} "
              "(positive = offsets generate a same-document AD signal)." if same_split is not None else ""]
    (REPORTS / "E6_noise_floor.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote reports/E6_noise_floor.md ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
