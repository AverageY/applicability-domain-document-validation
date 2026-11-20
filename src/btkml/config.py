"""Project-wide configuration and constants."""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
CACHE = RAW / "cache"
REPORTS = ROOT / "reports"
CONFIG = ROOT / "config"

for _p in (RAW, INTERIM, PROCESSED, CACHE, REPORTS, CONFIG):
    _p.mkdir(parents=True, exist_ok=True)

# --- Biological identifiers ------------------------------------------------
BTK_CHEMBL_ID = "CHEMBL5251"          # human Tyrosine-protein kinase BTK
BTK_UNIPROT = "Q06187"                 # human BTK
BTK_GENE_ID = 695                      # NCBI Gene ID, human BTK
BTK_NAMES = ("btk", "bruton")

# --- Activity thresholds (original rule set) ------------------------
ACTIVE_CUTOFF_NM = 100.0               # IC50 < 100 nM   -> active
INACTIVE_CUTOFF_NM = 10_000.0          # IC50 > 10,000 nM -> inactive
# grey zone between the two is dropped from classification

# --- Curation filters ------------------------------------------------------
MIN_HEAVY_ATOMS = 8
MAX_HEAVY_ATOMS = 90
MIN_MW = 120.0
MAX_MW = 1000.0

# --- HTTP ------------------------------------------------------------------
USER_AGENT = "btkml/0.1 (academic research; contact: local)"

# --- Reproducibility -------------------------------------------------------
RANDOM_SEED = 42
