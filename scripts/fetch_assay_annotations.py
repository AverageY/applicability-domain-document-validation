#!/usr/bin/env python
"""Fetch the record- and assay-level metadata needed for the assay-heterogeneity control.

The original curation kept only `standard_relation`, `assay_type` and `document_year`.
That is not enough to separate wild-type biochemical assays from mutant / cellular /
patent-derived measurements, which is the main alternative explanation for the temporal
collapse. This script re-pulls the fields required to do so.

Writes:
  data/raw/chembl/chembl_BTK_IC50_full.csv        activity records, full ChEMBL fields
  data/raw/chembl/chembl_BTK_assays.csv           one row per assay (confidence, variant, description)
  data/raw/bindingdb/bindingdb_BTK_IC50_full.csv  BindingDB rows with patent / sequence / source

Usage:
    python scripts/fetch_assay_annotations.py --source chembl
    python scripts/fetch_assay_annotations.py --source bindingdb
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import BTK_CHEMBL_ID, BTK_UNIPROT, RAW, CACHE  # noqa: E402
from btkml.http import CachedSession  # noqa: E402

ACT_FIELDS = [
    "activity_id", "molecule_chembl_id", "canonical_smiles", "standard_value",
    "standard_units", "standard_relation", "standard_upper_value", "standard_text_value",
    "relation", "pchembl_value", "assay_chembl_id", "assay_description", "assay_type",
    "assay_variant_accession", "assay_variant_mutation", "data_validity_comment",
    "data_validity_description", "document_year", "document_journal", "document_chembl_id",
    "target_organism", "target_pref_name", "bao_format", "bao_label",
    "potential_duplicate", "standard_flag",
]
ASSAY_FIELDS = [
    "assay_chembl_id", "confidence_score", "confidence_description", "variant_sequence",
    "description", "assay_type", "assay_cell_type", "assay_tissue", "bao_format",
    "relationship_type", "target_chembl_id",
]


def _get_json(sess: CachedSession, url: str, params: dict, tries: int = 4):
    for i in range(tries):
        try:
            return json.loads(sess.get(url, params))
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {i+1}/{tries} after {exc}", flush=True)
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed: {url} {params}")


def fetch_chembl(sess: CachedSession, target_id: str = BTK_CHEMBL_ID,
                 name: str = "BTK") -> None:
    base = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    params = {"target_chembl_id": target_id, "standard_type": "IC50", "limit": 1000}
    rows, offset = [], 0
    while True:
        d = _get_json(sess, base, {**params, "offset": offset})
        batch = d.get("activities", [])
        rows.extend(batch)
        total = d["page_meta"]["total_count"]
        print(f"activities {len(rows)}/{total}", flush=True)
        if not batch or len(rows) >= total:
            break
        offset += len(batch)

    df = pd.DataFrame(rows)
    missing = [c for c in ACT_FIELDS if c not in df.columns]
    if missing:
        print("WARNING missing activity fields:", missing, flush=True)
    df = df[[c for c in ACT_FIELDS if c in df.columns]].copy()
    out = RAW / "chembl" / f"chembl_{name}_IC50_full.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows, {df['assay_chembl_id'].nunique()} assays)", flush=True)

    # assay details, in chunks
    assay_ids = sorted(df["assay_chembl_id"].dropna().unique())
    abase = "https://www.ebi.ac.uk/chembl/api/data/assay.json"
    assays = []
    for i in range(0, len(assay_ids), 100):
        chunk = assay_ids[i:i + 100]
        d = _get_json(sess, abase,
                      {"assay_chembl_id__in": ",".join(chunk), "limit": 100})
        assays.extend(d.get("assays", []))
        print(f"assays {len(assays)}/{len(assay_ids)}", flush=True)
    adf = pd.DataFrame(assays)
    adf = adf[[c for c in ASSAY_FIELDS if c in adf.columns]].copy()
    aout = RAW / "chembl" / f"chembl_{name}_assays.csv"
    adf.to_csv(aout, index=False)
    print(f"wrote {aout} ({len(adf)} assays)", flush=True)


def fetch_bindingdb(sess: CachedSession) -> None:  # sess unused; local dump
    zip_path = RAW / "bindingdb" / "BindingDB_All_202611_tsv.zip"
    if not zip_path.exists():
        raise SystemExit(f"BindingDB dump missing: {zip_path}")

    def find(cols, *needles):
        for c in cols:
            low = c.lower()
            if all(n.lower() in low for n in needles):
                return c
        return None

    keep = {
        "BindingDB MonomerID": "monomer_id",
        "Ligand SMILES": "smiles",
        "IC50 (nM)": "ic50_nm",
        "Date of publication": "pub_date",
        "PMID": "pmid",
        "Patent Number": "patent",
        "Curation/DataSource": "curation_source",
        "Target Name": "target_name",
        "Target Source Organism According to Curator or DataSource": "organism",
        "BindingDB Reactant_set_id": "assay_id",
        "BindingDB Target Chain Sequence 1": "target_seq1",
        "Article DOI": "article_doi",
        "BindingDB Entry DOI": "entry_doi",
        "UniProt (SwissProt) Primary ID of Target Chain 1": "uniprot1",
    }
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".tsv"))
        print("reading", member, flush=True)
        with zf.open(member) as fh:
            reader = pd.read_csv(fh, sep="\t", chunksize=100_000, low_memory=False,
                                 on_bad_lines="skip")
            for i, chunk in enumerate(reader):
                cols = list(chunk.columns)
                tname = find(cols, "target", "name")
                uniprot_cols = [c for c in cols if "uniprot" in c.lower()]
                mask = pd.Series(False, index=chunk.index)
                for uc in uniprot_cols:
                    mask |= chunk[uc].astype(str).str.contains(BTK_UNIPROT, na=False)
                if tname:
                    mask |= (chunk[tname].astype(str).str.lower()
                             .str.contains("btk|bruton", regex=True, na=False))
                sub = chunk.loc[mask]
                if sub.empty:
                    continue
                present = {src: dst for src, dst in keep.items() if src in sub.columns}
                out = sub[list(present)].rename(columns=present).copy()
                for dst in keep.values():
                    if dst not in out.columns:
                        out[dst] = pd.NA
                frames.append(out[list(keep.values())])
                print(f"chunk {i}: {len(sub)} BTK rows", flush=True)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(keep.values()))
    out = RAW / "bindingdb" / "bindingdb_BTK_IC50_full.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["chembl", "bindingdb"], required=True)
    ap.add_argument("--target", default=BTK_CHEMBL_ID)
    ap.add_argument("--name", default="BTK")
    args = ap.parse_args()
    sess = CachedSession(CACHE)
    if args.source == "chembl":
        fetch_chembl(sess, args.target, args.name)
    else:
        fetch_bindingdb(sess)


if __name__ == "__main__":
    main()
