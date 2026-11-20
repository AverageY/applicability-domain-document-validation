"""Retrieval of BTK bioactivity data from ChEMBL, BindingDB and PubChem.

Each fetcher returns a DataFrame in a common raw schema:

    source, source_id, smiles, ic50_nm, relation, assay_type,
    assay_id, year, target_name, species, pubmed_id
"""
from __future__ import annotations

import csv
import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import (BTK_CHEMBL_ID, BTK_GENE_ID, BTK_UNIPROT, RAW)
from .http import CachedSession

log = logging.getLogger(__name__)

RAW_COLUMNS = [
    "source", "source_id", "smiles", "ic50_nm", "relation", "assay_type",
    "assay_id", "year", "target_name", "species", "pubmed_id",
]


def _manifest(name: str, df: pd.DataFrame, extra: dict | None = None) -> None:
    manifest = {
        "source": name,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_records": int(len(df)),
        "columns": list(df.columns),
        **(extra or {}),
    }
    path = RAW / f"{name}_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    log.info("wrote %s (%d records)", path.name, len(df))


# ---------------------------------------------------------------------------
# ChEMBL
# ---------------------------------------------------------------------------
def fetch_chembl(sess: CachedSession, standard_type: str = "IC50") -> pd.DataFrame:
    base = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    params = {"target_chembl_id": BTK_CHEMBL_ID, "standard_type": standard_type, "limit": 1000}
    rows: list[dict] = []
    offset = 0
    while True:
        data = json.loads(sess.get(base, {**params, "offset": offset}))
        batch = data.get("activities", [])
        rows.extend(batch)
        total = data["page_meta"]["total_count"]
        log.info("ChEMBL: %d/%d", len(rows), total)
        if not batch or len(rows) >= total:
            break
        offset += len(batch)

    df = pd.DataFrame(rows)
    keep = {
        "activity_id": "activity_id",
        "molecule_chembl_id": "source_id",
        "canonical_smiles": "smiles",
        "standard_value": "value",
        "standard_units": "units",
        "standard_relation": "relation",
        "assay_chembl_id": "assay_id",
        "assay_type": "assay_type",
        "target_organism": "species",
        "target_pref_name": "target_name",
        "document_year": "year",
    }
    df = df[list(keep)].rename(columns=keep)
    # normalise everything to nanomolar
    factor = df["units"].map({"nM": 1.0, "uM": 1e3, "mM": 1e6, "M": 1e9, "pM": 1e-3})
    df["ic50_nm"] = pd.to_numeric(df["value"], errors="coerce") * factor
    df = df.drop(columns=["value", "units"])
    df["source"] = "chembl"
    df["pubmed_id"] = pd.NA

    out = RAW / "chembl" / f"chembl_BTK_{standard_type}_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    _manifest(f"chembl_{standard_type}", df,
              {"target": BTK_CHEMBL_ID, "standard_type": standard_type,
               "file": str(out.relative_to(RAW.parent))})
    return df


# ---------------------------------------------------------------------------
# BindingDB
# ---------------------------------------------------------------------------
def _find_col(cols: list[str], *needles: str) -> str | None:
    for c in cols:
        low = c.lower()
        if all(n.lower() in low for n in needles):
            return c
    return None


def fetch_bindingdb(sess: CachedSession, zip_path: Path | None = None) -> pd.DataFrame:
    zip_path = zip_path or (RAW / "bindingdb" / "BindingDB_All_202611_tsv.zip")
    if not zip_path.exists():
        raise FileNotFoundError(f"BindingDB dump missing: {zip_path}")

    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".tsv"))
        log.info("BindingDB: reading %s", member)
        with zf.open(member) as fh:
            reader = pd.read_csv(fh, sep="\t", chunksize=100_000,
                                 low_memory=False, on_bad_lines="skip")
            for i, chunk in enumerate(reader):
                cols = list(chunk.columns)
                smi = _find_col(cols, "ligand", "smiles") or _find_col(cols, "smiles")
                ic50 = _find_col(cols, "ic50") or _find_col(cols, "IC50")
                tname = _find_col(cols, "target", "name")
                org = _find_col(cols, "organism")
                pmid = _find_col(cols, "pubmed") or _find_col(cols, "pmid")
                year_col = _find_col(cols, "date", "publication")
                uniprot_cols = [c for c in cols if "uniprot" in c.lower()]

                mask = pd.Series(False, index=chunk.index)
                for uc in uniprot_cols:
                    mask |= chunk[uc].astype(str).str.contains(BTK_UNIPROT, na=False)
                if tname:
                    mask |= chunk[tname].astype(str).str.lower().str.contains("btk|bruton", regex=True, na=False)
                sub = chunk.loc[mask]
                if sub.empty:
                    continue
                sub = sub.assign(
                    source="bindingdb",
                    source_id=(sub["BindingDB MonomerID"].astype(str)
                               if "BindingDB MonomerID" in cols else pd.NA),
                    smiles=sub[smi] if smi else pd.NA,
                    ic50_nm=pd.to_numeric(sub[ic50], errors="coerce") if ic50 else pd.NA,
                    relation="=",
                    assay_type="",
                    assay_id=sub.get(_find_col(cols, "bindingdb", "reactant") or "", pd.NA),
                    year=(sub[year_col].astype(str).str.extract(r"(\d{4})")[0]
                          if year_col else pd.NA),
                    target_name=sub[tname] if tname else "BTK",
                    species=sub[org] if org else "Homo sapiens",
                    pubmed_id=sub[pmid] if pmid else pd.NA,
                )
                frames.append(sub[RAW_COLUMNS])
                log.info("BindingDB chunk %d: %d BTK rows", i, len(sub))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=RAW_COLUMNS)
    out = RAW / "bindingdb" / "bindingdb_BTK_IC50_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    _manifest("bindingdb", df, {"target": BTK_UNIPROT, "file": str(out.relative_to(RAW.parent))})
    return df


# ---------------------------------------------------------------------------
# PubChem
# ---------------------------------------------------------------------------
def _parse_concise(text: str) -> list[dict]:
    rows = []
    for row in csv.reader(io.StringIO(text)):
        if not row or row[0] == "AID" or not row[0].strip():
            continue
        rows.append(row)
    return rows


def fetch_pubchem(sess: CachedSession, batch_size: int = 50) -> pd.DataFrame:
    aid_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/target/genesymbol/BTK/aids/JSON"
    aids = json.loads(sess.get(aid_url))["IdentifierList"]["AID"]
    log.info("PubChem: %d BTK-linked assays", len(aids))

    records: list[dict] = []
    for start in range(0, len(aids), batch_size):
        chunk = aids[start:start + batch_size]
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/" + ",".join(map(str, chunk)) + "/concise/CSV"
        try:
            text = sess.get(url).decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            log.warning("PubChem batch %d failed: %s", start, exc)
            continue
        for r in _parse_concise(text):
            if len(r) < 12:
                continue
            aid, sid, cid, outcome, acc, gene, val, aname, aname_full, atype, pmid, _ = r[:12]
            if gene.strip() != str(BTK_GENE_ID):
                continue
            if "ic50" not in aname.lower():
                continue
            try:
                val_nm = float(val) * 1000.0
            except ValueError:
                continue
            records.append({
                "source": "pubchem",
                "source_id": cid or sid,
                "smiles": None,
                "ic50_nm": val_nm,
                "relation": "=",
                "assay_type": atype,
                "assay_id": aid,
                "year": pd.NA,
                "target_name": "BTK",
                "species": "Homo sapiens",
                "pubmed_id": pmid,
                "cid": cid,
            })
        log.info("PubChem: %d/%d assays scanned, %d IC50 rows",
                 min(start + batch_size, len(aids)), len(aids), len(records))

    df = pd.DataFrame(records)
    if df.empty:
        log.warning("PubChem: no IC50 rows recovered")
        return df
    # resolve CID -> isomeric SMILES
    cids = sorted({c for c in df.get("cid", pd.Series(dtype=str)).dropna().astype(str) if c.isdigit()})
    smi_map: dict[str, str] = {}
    for start in range(0, len(cids), 100):
        chunk = cids[start:start + 100]
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
               + ",".join(chunk) + "/property/IsomericSMILES/JSON")
        try:
            data = json.loads(sess.get(url))
            for p in data["PropertyTable"]["Properties"]:
                smi_map[str(p["CID"])] = p.get("SMILES") or p.get("IsomericSMILES")
        except Exception as exc:  # noqa: BLE001
            log.warning("PubChem SMILES batch %d failed: %s", start, exc)
    df["smiles"] = df["cid"].astype(str).map(smi_map)
    df = df.drop(columns=["cid"])

    out = RAW / "pubchem" / "pubchem_BTK_IC50_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    _manifest("pubchem", df, {"gene_id": BTK_GENE_ID, "file": str(out.relative_to(RAW.parent))})
    return df
