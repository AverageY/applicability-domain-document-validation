#!/usr/bin/env python
"""R41: are the values compared across publications different values? Fits no model.

PART 1, the noise level of S4.1. E6 takes the molecules measured in at least two
publications (all years) and uses the SD of their per-publication mean pIC50.
This counts, for each target and in total:
  - molecules whose per-publication means are all the same number
    (max - min <= 1e-9), and within 0.01 log units;
  - molecules with at least one record that ChEMBL flags potential_duplicate,
    among the identical ones and among the others;
  - rows of the curated measurement set that carry that flag.
An identical value is not by itself proof of a copy. The flag is ChEMBL's own.

PART 2, labels from other publications (S5.5). For exactly the molecules E6
scored, this counts how often the replacement label equals the original label,
how many large-error marks change, and the AD AUC on the same molecules with the
original label.

PART 3, the noise level under two rules for repeated values. The main rule was
chosen before either result was computed (29 November 2026).
  - MAIN, identical-value rule: for each molecule, per-publication means that are
    identical (within 1e-9) count once. A molecule left with one value drops out.
    Its SD (ddof=1) is taken over the distinct values.
  - COMPARISON, flag rule: records that ChEMBL flags potential_duplicate are
    removed first. Then E6's own definition applies, so identical values that
    carry no flag stay in.
Both keep E6's other rules: sigma is the root mean square of the molecule SDs,
and a target needs at least 5 molecules. Only the noise estimate changes. The
study data, models and predictions do not. The noise-scaled error limits of S4.1
are recomputed under each rule from the frozen errors and similarities.

CONTROLS, each of which stops the run if it fails:
  - sigma, sigma_median and the molecule count reproduce E6 for all 39 targets;
  - the rebuilt condition A test labels equal the labels in the frozen
    prediction files;
  - the eligible targets, molecule counts, AUCs and large-error shares of the
    replaced-label test reproduce E6;
  - with E6's own sigma, the six noise-scaled mean AUCs reproduce E6.

Calls document_split_matched.build(), so it needs data/raw/chembl and it
rewrites data/interim/standardized_cache.json. Run it on a copy.
Writes reports/R41_noise_copies.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import CUT, build, seen_cell  # noqa: E402
from E6_noise_floor import load_raw, max_sim  # noqa: E402

IDENTICAL = 1e-9
NEAR = 0.01


def need(ok: bool, what: str) -> None:
    if not ok:
        raise SystemExit(f"control failed: {what}")


def noise_inputs(raw: pd.DataFrame) -> dict:
    per_doc = raw.groupby(["inchikey", "doc_id"])["pchembl"].mean().reset_index()
    g = per_doc.groupby("inchikey")["pchembl"].agg(["std", "count", "min", "max"])
    multi = g[g["count"] >= 2]
    spread = multi["max"] - multi["min"]
    same = spread <= IDENTICAL
    flag = raw["potential_duplicate"] == 1
    flagged = multi.index.isin(set(raw.loc[flag, "inchikey"]))
    return {
        "sigma": float(np.sqrt((multi["std"].dropna() ** 2).mean())),
        "sigma_median": float(abs(multi["std"].median())),
        "n_multi": int(len(multi)),
        "n_identical": int(same.sum()),
        "n_within_0_01": int((spread <= NEAR).sum()),
        "n_flagged": int(flagged.sum()),
        "n_identical_flagged": int((same.to_numpy() & flagged).sum()),
        "n_not_identical_flagged": int((~same.to_numpy() & flagged).sum()),
        "n_rows": int(len(raw)),
        "n_rows_flagged": int(flag.sum()),
    }


CELLS = ["seen_same", "unseen_same", "unseen_future"]
MIN_MOLECULES = 5


def rms(sds: list[float]) -> dict | None:
    if len(sds) < MIN_MOLECULES:
        return None
    return {"sigma": float(np.sqrt(np.mean(np.square(sds)))), "n_molecules": int(len(sds))}


def distinct(values: np.ndarray) -> list[float]:
    kept: list[float] = []
    for v in np.sort(values):
        if not kept or v - kept[-1] > IDENTICAL:
            kept.append(float(v))
    return kept


def sigma_rules(raw: pd.DataFrame) -> dict:
    per_doc = raw.groupby(["inchikey", "doc_id"])["pchembl"].mean().reset_index()
    main_sds = []
    for _, values in per_doc.groupby("inchikey")["pchembl"]:
        d = distinct(values.to_numpy(float))
        if len(d) >= 2:
            main_sds.append(float(np.std(d, ddof=1)))
    kept = raw[raw["potential_duplicate"] != 1]
    pd2 = kept.groupby(["inchikey", "doc_id"])["pchembl"].mean().reset_index()
    g = pd2.groupby("inchikey")["pchembl"].agg(["std", "count"])
    flag_sds = g.loc[g["count"] >= 2, "std"].to_list()
    out = {"identical_value_rule": rms(main_sds), "flag_rule": rms(flag_sds)}
    if out["flag_rule"] is not None:
        out["flag_rule"]["n_still_identical"] = int(sum(s <= IDENTICAL for s in flag_sds))
    return out


def scaled_limits(sigma: dict[str, float]) -> dict:
    """Mean AD AUC with large errors set at k times each target's sigma, as E6 (b)."""
    frames = {t: {c: pd.read_csv(PROCESSED / f"panel_ad_lgbm_{t}_{c}.csv") for c in CELLS}
              for t in sigma}
    out = {}
    for k in (2, 1):
        block = {}
        for c in CELLS:
            vals, skipped = {}, []
            for t in sorted(sigma):
                df = frames[t][c]
                y = (df["err"] > k * sigma[t]).to_numpy()
                if y.sum() >= 5 and (~y).sum() >= 5:
                    vals[t] = float(roc_auc_score(y, 1.0 - df["sim"].to_numpy()))
                else:
                    skipped.append(t)
            block[c] = {"mean_auc": float(np.mean(list(vals.values()))),
                        "n_targets": len(vals), "skipped": skipped}
        out[f"{k}_sigma"] = block
    return out


def summary(sig: dict[str, float]) -> dict:
    v = np.array(list(sig.values()))
    return {"n_targets": int(len(v)), "min": float(v.min()),
            "median": float(np.median(v)), "max": float(v.max())}


def replaced_labels(name: str, raw: pd.DataFrame) -> dict | None:
    """The same steps as E6 part (b), plus the comparison with the original label."""
    frozen = pd.read_csv(PROCESSED / f"panel_lgbm_{name}_seen_same.csv")[
        ["inchikey", "pred", "pchembl"]].rename(columns={"pchembl": "pchembl_frozen"})
    per_doc = raw[raw["year"] <= CUT].groupby(["inchikey", "doc_id"])["pchembl"].mean().reset_index()
    pre, _ = build(name, CUT)
    tr, te = seen_cell(pre)
    check = te[["inchikey", "pchembl"]].merge(frozen, on="inchikey", how="outer")
    need(len(check) == len(te) == len(frozen)
         and bool(np.allclose(check["pchembl"], check["pchembl_frozen"], atol=1e-9, rtol=0)),
         f"rebuilt condition A labels differ from the frozen file, {name}")
    modal = dict(zip(te["inchikey"], te["doc_id"]))
    other = per_doc[per_doc["inchikey"].isin(modal)]
    other = other[other.apply(lambda r: r["doc_id"] != modal.get(r["inchikey"]), axis=1)]
    xlab = other.groupby("inchikey")["pchembl"].median()
    sub = te[te["inchikey"].isin(xlab.index)].merge(frozen[["inchikey", "pred"]], on="inchikey", how="left")
    if len(sub) == 0:
        return None
    new = sub["inchikey"].map(xlab).to_numpy(float)
    old = sub["pchembl"].to_numpy(float)
    pred = sub["pred"].to_numpy(float)
    y_new = np.abs(pred - new) > 1.0
    y_old = np.abs(pred - old) > 1.0
    out = {
        "n": int(len(sub)),
        "n_label_identical": int((np.abs(new - old) <= IDENTICAL).sum()),
        "n_label_within_0_01": int((np.abs(new - old) <= NEAR).sum()),
        "n_error_mark_changed": int((y_new != y_old).sum()),
        "eligible": bool(len(sub) >= 30 and y_new.sum() >= 5 and (~y_new).sum() >= 5),
    }
    if out["eligible"]:
        risk = 1.0 - max_sim(sub["smiles"].tolist(), tr)
        out["auc_replaced_label"] = float(roc_auc_score(y_new, risk))
        out["prev_replaced_label"] = float(y_new.mean())
        out["auc_original_label_same_molecules"] = (
            float(roc_auc_score(y_old, risk)) if y_old.any() and (~y_old).any() else None)
    return out


def main() -> None:
    t0 = time.time()
    e6 = json.loads((REPORTS / "E6_noise_floor.json").read_text())
    names = sorted(json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"])
    need(sorted(e6["sigma_noise"]) == names, "E6 and the panel list different targets")
    noise, xdoc, rules = {}, {}, {}
    for name in names:
        raw = load_raw(name)
        n = noise_inputs(raw)
        want = e6["sigma_noise"][name]
        need(abs(n["sigma"] - want["sigma"]) < 1e-12
             and abs(n["sigma_median"] - want["sigma_median"]) < 1e-12
             and n["n_multi"] == want["n_compounds"], f"E6 noise values not reproduced, {name}")
        noise[name] = n
        rules[name] = sigma_rules(raw)
        x = replaced_labels(name, raw)
        if x is not None:
            xdoc[name] = x
        print(f"{name:9} multi {n['n_multi']:5d} identical {n['n_identical']:5d} "
              f"| replaced-label n {x['n'] if x else 0:4d}", flush=True)

    eligible = {t: v for t, v in xdoc.items() if v["eligible"]}
    want = e6["crossdoc_labels"]
    need(sorted(eligible) == sorted(want), "eligible targets differ from E6")
    for t, v in eligible.items():
        need(v["n"] == want[t]["n"]
             and abs(v["auc_replaced_label"] - want[t]["auc_crossdoc_label"]) < 1e-9
             and abs(v["prev_replaced_label"] - want[t]["prev_crossdoc"]) < 1e-9,
             f"E6 replaced-label result not reproduced, {t}")

    original = {t: noise[t]["sigma"] for t in names}
    repro = scaled_limits(original)
    for k, key in ((2, "auc_threshold_2sigma"), (1, "auc_threshold_1sigma")):
        for c in CELLS:
            vals = [e6[key][t][c] for t in e6[key] if e6[key][t].get(c) is not None]
            got = repro[f"{k}_sigma"][c]
            need(abs(got["mean_auc"] - float(np.mean(vals))) < 1e-12
                 and got["n_targets"] == len(vals),
                 f"noise-scaled AUC not reproduced, {k} sigma {c}")
    by_rule = {"as_published": {"sigma_summary": summary(original), "limits": repro}}
    for rule in ("identical_value_rule", "flag_rule"):
        sig = {t: rules[t][rule]["sigma"] for t in names if rules[t][rule] is not None}
        by_rule[rule] = {
            "sigma_summary": summary(sig),
            "targets_without_estimate": [t for t in names if rules[t][rule] is None],
            "n_molecules_total": int(sum(rules[t][rule]["n_molecules"] for t in sig)),
            "limits": scaled_limits(sig),
        }

    def total(block: dict, keys: list[str]) -> dict:
        return {k: int(sum(v[k] for v in block.values())) for k in keys}

    nk = ["n_multi", "n_identical", "n_within_0_01", "n_flagged", "n_identical_flagged",
          "n_not_identical_flagged", "n_rows", "n_rows_flagged"]
    xk = ["n", "n_label_identical", "n_label_within_0_01", "n_error_mark_changed"]
    out = {
        "definition": "see the script docstring",
        "n_targets": len(names),
        "noise_total": total(noise, nk),
        "n_targets_median_sd_zero": int(sum(v["sigma_median"] <= IDENTICAL for v in noise.values())),
        "n_targets_over_half_identical": int(sum(2 * v["n_identical"] > v["n_multi"] for v in noise.values())),
        "replaced_label_total_eligible": total(eligible, xk),
        "replaced_label_total_all_targets": total(xdoc, xk),
        "n_eligible_targets": len(eligible),
        "noise_by_rule": by_rule,
        "noise_by_rule_per_target": rules,
        "noise_per_target": noise,
        "replaced_label_per_target": xdoc,
    }
    (REPORTS / "R41_noise_copies.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nall controls passed")
    for k in ("noise_total", "n_targets_median_sd_zero", "n_targets_over_half_identical",
              "replaced_label_total_eligible", "replaced_label_total_all_targets"):
        print(k, out[k])
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
