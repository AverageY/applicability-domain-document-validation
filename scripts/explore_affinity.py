#!/usr/bin/env python
"""Explore whether Ki / Kd measurements can be pooled with IC50 for BTK.

Theory (Cheng-Prusoff):
    enzyme:  IC50 = Ki * (1 + [S]/Km)
    binding: IC50 = Ki * (1 + [L]/Kd_ligand)

Neither ChEMBL nor BindingDB stores [S]/Km or [L]/Kd per record, so a
per-compound conversion is not possible. This script tests the practical
alternative: treat pIC50, pKi, pKd as one pAffinity scale and measure how
well they actually agree on BTK.
"""
from __future__ import annotations

import logging
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from btkml.config import BTK_UNIPROT, RAW, REPORTS  # noqa: E402
from btkml.curate import standardize  # noqa: E402
from btkml.fetch import fetch_chembl  # noqa: E402
from btkml.http import CachedSession  # noqa: E402

log = logging.getLogger(__name__)
TYPES = ["IC50", "Ki", "Kd", "EC50"]
BDB_COLS = {"IC50": "IC50 (nM)", "Ki": "Ki (nM)", "Kd": "Kd (nM)", "EC50": "EC50 (nM)"}


def extract_bindingdb() -> pd.DataFrame:
    out = RAW / "bindingdb" / "bindingdb_BTK_affinity_raw.csv"
    if out.exists():
        return pd.read_csv(out)
    zp = RAW / "bindingdb" / "BindingDB_All_202611_tsv.zip"
    frames = []
    with zipfile.ZipFile(zp) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".tsv"))
        with zf.open(member) as fh:
            for i, chunk in enumerate(pd.read_csv(fh, sep="\t", chunksize=150_000,
                                                  low_memory=False, on_bad_lines="skip")):
                cols = list(chunk.columns)
                uni = [c for c in cols if "uniprot" in c.lower()]
                mask = pd.Series(False, index=chunk.index)
                for c in uni:
                    mask |= chunk[c].astype(str).str.contains(BTK_UNIPROT, na=False)
                mask |= chunk["Target Name"].astype(str).str.lower().str.contains(
                    "btk|bruton", regex=True, na=False)
                sub = chunk.loc[mask]
                if sub.empty:
                    continue
                keep = {"BindingDB MonomerID": "source_id", "Ligand SMILES": "smiles",
                        "Target Source Organism According to Curator or DataSource": "species"}
                keep.update({c: t for t, c in BDB_COLS.items()})
                frames.append(sub[list(keep)].rename(columns=keep))
                log.info("chunk %d: %d BTK rows", i, len(sub))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out, index=False)
    return df


def to_long(df: pd.DataFrame, source: str) -> pd.DataFrame:
    value_cols = [t for t in TYPES if t in df.columns]
    if not value_cols:
        return pd.DataFrame(columns=["source", "source_id", "smiles", "species",
                                     "measurement_type", "value_nm"])
    long = df.melt(id_vars=["source_id", "smiles", "species"],
                   value_vars=value_cols, var_name="measurement_type", value_name="value_nm")
    long = long.dropna(subset=["value_nm"])
    long["value_nm"] = pd.to_numeric(long["value_nm"], errors="coerce")
    long = long[long["value_nm"] > 0]
    long["source"] = source
    return long


def add_inchikey(df: pd.DataFrame) -> pd.DataFrame:
    uniq = df["smiles"].dropna().astype(str).unique()
    log.info("standardising %d unique SMILES", len(uniq))
    cache = {s: standardize(s) for s in uniq}
    df["inchikey"] = [(cache.get(s) or {}).get("inchikey") for s in df["smiles"].astype(str)]
    return df.dropna(subset=["inchikey"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sess = CachedSession()

    bdb = extract_bindingdb()
    bdb_long = to_long(bdb.rename(columns={"monomer": "source_id"}), "bindingdb")

    chembl_frames = []
    for t in TYPES:
        df = fetch_chembl(sess, t).rename(columns={"ic50_nm": t})
        chembl_frames.append(to_long(df, "chembl"))
    chembl_long = pd.concat(chembl_frames, ignore_index=True)

    long = pd.concat([bdb_long, chembl_long], ignore_index=True)
    long = long[long["species"].astype(str).str.contains("human|homo sapiens", case=False, na=False)]
    long = add_inchikey(long)
    long["paff"] = 9.0 - np.log10(long["value_nm"].clip(lower=1e-6))

    # one median pAffinity per compound per measurement type
    comp = (long.groupby(["inchikey", "measurement_type"])["paff"].median()
            .unstack().rename(columns=lambda c: f"p{c}"))
    counts = long.groupby("measurement_type")["inchikey"].nunique()

    lines = ["# Ki / Kd vs IC50 — exploratory analysis", "",
             "## Unique BTK compounds per measurement type", ""]
    for t in TYPES:
        if t in counts:
            lines.append(f"- {t}: **{counts[t]:,}** unique compounds")
    lines += ["", "## Agreement with IC50 (per-compound medians)", "",
              "| comparison | n | median Δ | IQR | MAE | Pearson r | Spearman ρ | |Δ|≤0.5 | |Δ|>1.0 |",
              "|---|---|---|---|---|---|---|---|---|"]

    pairs = [("pKi", "pIC50", "Ki − IC50"), ("pKd", "pIC50", "Kd − IC50"),
             ("pEC50", "pIC50", "EC50 − IC50"), ("pKi", "pKd", "Ki − Kd")]
    results = {}
    for a, b, name in pairs:
        if a not in comp or b not in comp:
            continue
        sub = comp[[a, b]].dropna()
        if len(sub) < 10:
            continue
        d = sub[a] - sub[b]
        results[name] = {"n": int(len(sub)), "median_delta": float(d.median()),
                         "iqr": float(d.quantile(.75) - d.quantile(.25)),
                         "mae": float(d.abs().mean()),
                         "pearson": float(sub[a].corr(sub[b])),
                         "spearman": float(sub[a].corr(sub[b], method="spearman")),
                         "within_0.5": float((d.abs() <= 0.5).mean()),
                         "beyond_1.0": float((d.abs() > 1.0).mean())}
        r = results[name]
        lines.append(f"| {name} | {r['n']:,} | {r['median_delta']:+.2f} | {r['iqr']:.2f} | "
                     f"{r['mae']:.2f} | {r['pearson']:.3f} | {r['spearman']:.3f} | "
                     f"{r['within_0.5']*100:.0f}% | {r['beyond_1.0']*100:.0f}% |")

    # compounds recovered by pooling Ki/Kd
    with_ic50 = set(comp["pIC50"].dropna().index) if "pIC50" in comp else set()
    with_ki = set(comp["pKi"].dropna().index) if "pKi" in comp else set()
    with_kd = set(comp["pKd"].dropna().index) if "pKd" in comp else set()
    lines += ["", "## Coverage gained by pooling", "",
              f"- compounds with IC50 only: **{len(with_ic50 - with_ki - with_kd):,}**",
              f"- compounds with Ki but no IC50: **{len(with_ki - with_ic50):,}**",
              f"- compounds with Kd but no IC50: **{len(with_kd - with_ic50):,}**",
              f"- compounds with any affinity (IC50 ∪ Ki ∪ Kd): **{len(with_ic50 | with_ki | with_kd):,}**"]

    # Cheng-Prusoff sensitivity
    lines += ["", "## Cheng–Prusoff sensitivity", "",
              "If `[S]/Km` (or `[L]/Kd`) is unknown, the IC50→Ki offset is a *constant per assay*, not per compound:",
              "", "| [S]/Km | IC50 / Ki | log10 offset |", "|---|---|---|"]
    for ratio in (0.1, 0.3, 1.0, 3.0, 10.0):
        lines.append(f"| {ratio} | {1+ratio:.1f}× | {np.log10(1+ratio):.2f} |")
    lines += ["", "A fixed correction would be wrong for any compound measured under a different "
              "substrate concentration — which is most of them."]

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "affinity_comparison.md").write_text("\n".join(lines))
    comp.to_csv(REPORTS / "affinity_per_compound.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("pKi", "pIC50", "Ki"), ("pKd", "pIC50", "Kd")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (a, b, label) in zip(axes[:2], panels):
        if a in comp and b in comp:
            sub = comp[[a, b]].dropna()
            ax.scatter(sub[b], sub[a], s=6, alpha=.4)
            lo, hi = min(sub.min()), max(sub.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set_xlabel("pIC50"); ax.set_ylabel(f"p{label}")
            ax.set_title(f"IC50 vs {label} (n={len(sub):,})")
    if "pKi" in comp and "pIC50" in comp:
        d = (comp["pKi"] - comp["pIC50"]).dropna()
        axes[2].hist(d, bins=50, color="#457b9d")
        axes[2].axvline(0, c="k", ls="--")
        axes[2].set_xlabel("pKi − pIC50"); axes[2].set_ylabel("compounds")
        axes[2].set_title(f"Δ median {d.median():+.2f}, MAE {d.abs().mean():.2f}")
    fig.tight_layout()
    fig.savefig(REPORTS / "affinity_comparison.png", dpi=150)
    log.info("wrote %s", REPORTS / "affinity_comparison.md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
