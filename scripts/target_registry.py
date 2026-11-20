#!/usr/bin/env python
"""Resolve the expanded target panel against ChEMBL.

For each candidate gene symbol, query the ChEMBL target search endpoint and keep
only human SINGLE PROTEIN targets whose component synonyms contain the symbol.
This avoids the protein-protein-interaction entries that share a gene synonym.
Known panel targets are pinned to their verified ChEMBL ids.

Output: reports/target_registry.json
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BASE = "https://www.ebi.ac.uk/chembl/api/data"

# Pinned ids for the seven targets already validated in the paper.
PINNED = {
    "BTK": "CHEMBL5251", "EGFR": "CHEMBL203", "PIK3CA": "CHEMBL4005",
    "JAK3": "CHEMBL2148", "MAPK14": "CHEMBL260", "ABL1": "CHEMBL1862",
    "AURKA": "CHEMBL4722",
}

CANDIDATES = {
    # panel targets already validated in the paper
    "BTK": "BTK", "EGFR": "EGFR", "PIK3CA": "PIK3CA", "JAK3": "JAK3",
    "MAPK14": "MAPK14", "ABL1": "ABL1", "AURKA": "AURKA",
    # additional kinases spanning the kinome
    "SRC": "SRC", "LCK": "LCK", "SYK": "SYK", "JAK1": "JAK1", "JAK2": "JAK2",
    "TYK2": "TYK2", "CDK2": "CDK2", "CDK4": "CDK4", "CDK9": "CDK9",
    "MAPK1": "ERK2", "MAPK3": "ERK1", "AKT1": "AKT1", "MTOR": "MTOR",
    "BRAF": "BRAF", "KDR": "KDR", "FGFR1": "FGFR1", "IGF1R": "IGF1R",
    "MET": "MET", "PIM1": "PIM1", "CHEK1": "CHK1", "PLK1": "PLK1",
    "PIK3CB": "PIK3CB", "PIK3CD": "PIK3CD", "PRKACA": "PKACA",
    "GSK3B": "GSK3B", "ROCK1": "ROCK1", "CSNK2A1": "CK2A1",
    # non-kinase comparison set (different target classes)
    "PTGS2": "COX2", "ALOX5": "ALOX5", "F2": "THROMBIN", "F10": "FXA",
    "DPP4": "DPP4", "ESR1": "ERALPHA", "AR": "AR", "NR3C1": "GR",
    "PPARG": "PPARG", "HMGCR": "HMGCR", "CA2": "CA2", "ACHE": "ACHE",
    "MAOA": "MAOA", "PDE5A": "PDE5A", "ACE": "ACE", "ADRB2": "ADRB2",
}


def get(url: str, tries: int = 4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            pass
    return None


def resolve_one(item: tuple[str, str]) -> tuple[str, dict]:
    symbol, name = item
    if name in PINNED:
        return name, {"symbol": symbol, "target_chembl_id": PINNED[name], "pinned": True}
    q = f"{BASE}/target/search.json?q={urllib.parse.quote(symbol)}&limit=25"
    d = get(q)
    if not d:
        return name, {"symbol": symbol, "target_chembl_id": None, "error": "no response"}
    best = None
    for t in d.get("targets", []):
        if t.get("organism") != "Homo sapiens":
            continue
        if t.get("target_type") != "SINGLE PROTEIN":
            continue
        comps = t.get("target_components") or []
        if len(comps) != 1:
            continue
        syn = {s.get("component_synonym") for s in
               (comps[0].get("target_component_synonyms") or [])}
        if symbol not in syn:
            continue
        # prefer the shortest canonical name (the base target, not a fusion)
        key = (len(t.get("pref_name") or ""), t["target_chembl_id"])
        if best is None or key < best[0]:
            best = (key, t)
    if best is None:
        return name, {"symbol": symbol, "target_chembl_id": None, "error": "not found"}
    t = best[1]
    return name, {"symbol": symbol, "target_chembl_id": t["target_chembl_id"],
                  "pref_name": t.get("pref_name")}


def main() -> None:
    out = {}
    items = list(CANDIDATES.items())
    with ThreadPoolExecutor(max_workers=5) as ex:
        for name, rec in ex.map(resolve_one, items):
            out[name] = rec
            print(f"{rec['symbol']:8} -> {str(rec.get('target_chembl_id')):15} "
                  f"{rec.get('pref_name', '')}", flush=True)
    path = ROOT / "reports" / "target_registry.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
    ok = sum(1 for v in out.values() if v.get("target_chembl_id"))
    print(f"\nwrote {path}: {ok}/{len(out)} resolved")


if __name__ == "__main__":
    main()
