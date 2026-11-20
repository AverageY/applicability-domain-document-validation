"""Standardisation, filtering, deduplication and activity labelling.

Pipeline
--------
raw records -> RDKit standardisation (cleanup, largest fragment, uncharge)
            -> canonical SMILES + InChIKey
            -> structural / property filters
            -> measurement-level table
            -> compound-level aggregation (median pIC50 per InChIKey)
            -> active / inactive / grey labels
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from .config import (ACTIVE_CUTOFF_NM, INACTIVE_CUTOFF_NM, INTERIM, MAX_HEAVY_ATOMS,
                     MAX_MW, MIN_HEAVY_ATOMS, MIN_MW, PROCESSED, RAW, REPORTS)

RDLogger.DisableLog("rdApp.*")
log = logging.getLogger(__name__)

_UNCHARGER = rdMolStandardize.Uncharger()
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)


# ---------------------------------------------------------------------------
# Standardisation
# ---------------------------------------------------------------------------
def standardize(smiles: str) -> dict | None:
    """Clean, desalt and canonicalise one SMILES. Returns None on failure."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = rdMolStandardize.FragmentParent(mol)   # keep largest fragment
        mol = _UNCHARGER.uncharge(mol)
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            return None
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
        can = Chem.MolToSmiles(mol, isomericSmiles=True)
        inchikey = Chem.MolToInchiKey(mol)
        inchi = Chem.MolToInchi(mol)
    except Exception:  # noqa: BLE001
        return None
    if not can or not inchikey:
        return None

    has_carbon = any(a.GetSymbol() == "C" for a in mol.GetAtoms())
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:  # noqa: BLE001  (RDKit "bad any cast" on odd structures)
        scaffold = ""
    try:
        desc = {
            "smiles": can,
            "inchikey": inchikey,
            "inchi": inchi,
            "mw": Descriptors.MolWt(mol),
            "logp": Descriptors.MolLogP(mol),
            "tpsa": Descriptors.TPSA(mol),
            "hbd": rdMolDescriptors.CalcNumHBD(mol),
            "hba": rdMolDescriptors.CalcNumHBA(mol),
            "rotb": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "rings": rdMolDescriptors.CalcNumRings(mol),
            "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(mol),
            "has_carbon": has_carbon,
            "pains": _PAINS_CATALOG.HasMatch(mol),
            "scaffold": scaffold,
        }
    except Exception:  # noqa: BLE001
        return None
    return desc


def _safe_standardize(smiles: str) -> dict | None:
    try:
        return standardize(smiles)
    except Exception:  # noqa: BLE001
        return None


def standardize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise unique raw SMILES once, then map back (disk-cached)."""
    uniq = df["smiles"].dropna().astype(str).unique()
    cache_path = INTERIM / "standardized_cache.json"
    cache: dict = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except json.JSONDecodeError:
            cache = {}
    todo = [s for s in uniq if s not in cache]
    log.info("standardising %d unique SMILES (%d cached, %d new)",
             len(uniq), len(uniq) - len(todo), len(todo))
    for s in todo:
        cache[s] = _safe_standardize(s)
    try:
        cache_path.write_text(json.dumps(cache))
    except (TypeError, OSError):
        pass
    ok = sum(v is not None for v in (cache[s] for s in uniq))
    log.info("standardised OK: %d/%d (%.1f%%)", ok, len(uniq), 100 * ok / max(len(uniq), 1))

    rows = [cache.get(s) for s in df["smiles"].astype(str)]
    desc = pd.DataFrame([r if isinstance(r, dict) else {} for r in rows], index=df.index)
    out = pd.concat([df.drop(columns=["smiles"]), desc], axis=1)
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _median(x: pd.Series) -> float:
    return float(np.median(x))


def aggregate_compounds(meas: pd.DataFrame) -> pd.DataFrame:
    """Collapse measurements to one row per InChIKey (median pIC50).

    Per compound: use equality measurements when the compound has any,
    otherwise fall back to censored (< / >) measurements.
    """
    meas = meas.copy()
    has_eq = meas.groupby("inchikey")["relation"].transform(lambda s: (s == "=").any())
    use = meas[(meas["relation"] == "=") | (~has_eq)].copy()
    use["pchembl"] = 9.0 - np.log10(use["ic50_nm"].clip(lower=1e-6))

    grp = use.groupby("inchikey")
    agg = grp.agg(
        pchembl=("pchembl", _median),
        pchembl_min=("pchembl", "min"),
        pchembl_max=("pchembl", "max"),
        pchembl_std=("pchembl", "std"),
        n_measurements=("pchembl", "size"),
        smiles=("smiles", "first"),
        scaffold=("scaffold", "first"),
        mw=("mw", "first"),
        logp=("logp", "first"),
        tpsa=("tpsa", "first"),
        hbd=("hbd", "first"),
        hba=("hba", "first"),
        rotb=("rotb", "first"),
        rings=("rings", "first"),
        aromatic_rings=("aromatic_rings", "first"),
        heavy_atoms=("heavy_atoms", "first"),
        fraction_csp3=("fraction_csp3", "first"),
        pains=("pains", "first"),
    ).reset_index()

    # provenance
    src = grp["source"].apply(lambda s: "|".join(sorted(set(s)))).rename("sources")
    nsrc = grp["source"].nunique().rename("n_sources")
    agg = agg.merge(src, on="inchikey").merge(nsrc, on="inchikey")
    for name in ("chembl", "bindingdb", "pubchem"):
        sub = (use[use["source"] == name].groupby("inchikey")["pchembl"]
               .median().rename(f"pchembl_{name}"))
        agg = agg.merge(sub, on="inchikey", how="left")

    agg["ic50_nm"] = 10 ** (9.0 - agg["pchembl"])
    agg["n_censored"] = meas[meas["relation"] != "="].groupby("inchikey").size() \
        .reindex(agg["inchikey"]).fillna(0).astype(int).values

    def label(ic50: float) -> str:
        if ic50 < ACTIVE_CUTOFF_NM:
            return "active"
        if ic50 > INACTIVE_CUTOFF_NM:
            return "inactive"
        return "grey"

    agg["label"] = agg["ic50_nm"].map(label)
    return agg.sort_values(["label", "pchembl"], ascending=[True, False]).reset_index(drop=True)


_WARHEAD_PATTERNS = {
    "acrylamide": "[NX3][CX3](=[OX1])[CX3]=[CX3]",
    "michael_acceptor": "[CX3]=[CX3][CX3](=[OX1])",
    "vinyl_sulfone": "[CX3]=[CX3]S(=O)(=O)",
}


def annotate_warheads(compounds: pd.DataFrame) -> pd.DataFrame:
    """Flag common covalent electrophiles (Cys481-directed BTK chemotypes)."""
    qs = {k: Chem.MolFromSmarts(v) for k, v in _WARHEAD_PATTERNS.items()}
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in compounds["smiles"]]
    for name, q in qs.items():
        compounds[f"warhead_{name}"] = [
            bool(m is not None and q is not None and m.HasSubstructMatch(q)) for m in mols
        ]
    compounds["covalent_warhead"] = compounds[[f"warhead_{k}" for k in qs]].any(axis=1)
    return compounds


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    paths = {
        "chembl": RAW / "chembl" / "chembl_BTK_IC50_raw.csv",
        "bindingdb": RAW / "bindingdb" / "bindingdb_BTK_IC50_raw.csv",
        "pubchem": RAW / "pubchem" / "pubchem_BTK_IC50_raw.csv",
    }
    frames = []
    for name, p in paths.items():
        if p.exists():
            f = pd.read_csv(p)
            f["source"] = name
            frames.append(f)
            log.info("%s: %d raw records", name, len(f))
        else:
            log.warning("%s raw file missing: %s", name, p)
    if not frames:
        raise FileNotFoundError("no raw data found; run the fetch step first")
    return pd.concat(frames, ignore_index=True)


def curate() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = load_raw()
    qc: dict = {"retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    qc["raw_records"] = int(len(raw))
    qc["raw_by_source"] = raw["source"].value_counts().to_dict()

    # keep only human target records
    if "species" in raw:
        human = raw["species"].astype(str).str.contains("human|homo sapiens", case=False, na=False)
        n_before = len(raw)
        raw = raw[human | raw["species"].isna()]
        qc["dropped_non_human"] = n_before - len(raw)

    df = standardize_frame(raw)
    qc["standardisation_failed"] = int(df["inchikey"].isna().sum())
    df = df[df["inchikey"].notna()].copy()

    # numeric activity
    df["ic50_nm"] = pd.to_numeric(df["ic50_nm"], errors="coerce")
    n = len(df)
    df = df[df["ic50_nm"].notna() & (df["ic50_nm"] > 0)]
    qc["dropped_missing_ic50"] = n - len(df)

    n = len(df)
    df = df[df["has_carbon"]]
    qc["dropped_inorganic"] = n - len(df)

    n = len(df)
    df = df[df["heavy_atoms"].between(MIN_HEAVY_ATOMS, MAX_HEAVY_ATOMS)
            & df["mw"].between(MIN_MW, MAX_MW)]
    qc["dropped_size"] = n - len(df)

    # measurement-level table
    meas = df[[
        "source", "source_id", "assay_id", "assay_type", "year", "pubmed_id",
        "relation", "ic50_nm", "smiles", "inchikey", "scaffold", "pains",
        "mw", "logp", "tpsa", "hbd", "hba", "rotb", "rings", "aromatic_rings",
        "heavy_atoms", "fraction_csp3",
    ]].copy()
    meas["pchembl"] = 9.0 - np.log10(meas["ic50_nm"].clip(lower=1e-6))
    INTERIM.mkdir(parents=True, exist_ok=True)
    meas.to_csv(INTERIM / "measurements.csv", index=False)

    compounds = aggregate_compounds(meas)
    compounds = annotate_warheads(compounds)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    compounds.to_csv(PROCESSED / "compounds_curated.csv", index=False)

    qc["measurements"] = int(len(meas))
    qc["unique_compounds"] = int(len(compounds))
    qc["label_counts"] = compounds["label"].value_counts().to_dict()
    qc["sources_per_compound"] = compounds["n_sources"].value_counts().to_dict()
    qc["pains_compounds"] = int(compounds["pains"].sum())
    qc["covalent_compounds"] = int(compounds["covalent_warhead"].sum())
    qc["unique_scaffolds"] = int(compounds["scaffold"].nunique())

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "curation_qc.json").write_text(json.dumps(qc, indent=2))
    log.info("curation QC: %s", json.dumps(qc, indent=2))
    return meas, compounds, qc


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    curate()
