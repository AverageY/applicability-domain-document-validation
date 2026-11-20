# Why Applicability Domains Pass Conventional Validation: Close-Neighbour Provenance

Code, curated inputs, frozen outputs, and the frozen analysis reports backing
the manuscript (Kumar & Anjani, 2026). Every number in the manuscript and its
Supporting Information is generated programmatically from the frozen
per-compound artefacts in `data/processed/` and the frozen reports in
`reports/`.

## Contents

- `docs/` — the built submission PDFs: `manuscript_v6.pdf`, `manuscript_supplement_v6.pdf` and `preprint_chemrxiv.pdf` (manuscript and SI
  combined). The markdown sources and figure files they are built from are kept
  outside the published tree, so this folder holds the paper as readers see it.
- `scripts/` — the active pipeline: panel construction, models, AD analyses,
  every experiment cited in the paper, the full-panel variants (`*_full.py`),
  Table 7 and SI Table S1 producers, figures, PDF build.
- `src/btkml/` — shared library (config, curation, features, models, AD,
  splits).
- `data/processed/` — frozen per-compound artefacts (39 targets × 3
  conditions): LightGBM / random-forest / GNN predictions
  (`panel_{model}_{target}_{cell}.csv`) and AD similarities/errors
  (`panel_ad_lgbm_{target}_{cell}.csv`).
  All 351 prediction CSVs carry four vestigial columns from the prototype-era
  multi-source pipeline: `sources` (always `chembl`), `n_sources` (always 1),
  and `pchembl_bindingdb` / `pchembl_pubchem` (always empty). They are
  retained only so the frozen files stay byte-identical to the ones the
  reported numbers were computed from; no analysis reads them, and their
  emptiness is the positive record that the panel is ChEMBL-only.
- `reports/E8_metric_method_breadth.md` backs the manuscript's Figure 4, rebuilt
  from the full 39-target panel and the corrected out-of-fold conformal score;
  the `conformal_width` rows inside `reports/E8b_model_scores*.json/.md` are
  superseded (in-sample difficulty model) and carry a banner saying so.
- `reports/R3b_provenance_percompound_full.json` — per-compound neighbour
  provenance at full (uncapped) training size, the artefact behind the
  abstract's "10% at full training size". The older
  `R3_provenance_full_size.json` measures the same thing under the
  publication-level definition that `R4_percompound.py` supersedes, and is
  kept only for continuity — its 2.5% figure is *not* comparable to the
  paper's 9–10%.
- `reports/R9_condition_B_overlap_audit.json` — the two residual
  measurement-level overlaps in condition B, panel-wide (§4.5).
- `reports/` — the frozen analysis artefacts (JSON + MD) cited by the
  manuscript, including the full-panel reruns (`*_full.json`) and the E3
  reproduction check (`E3_cell_S_audit_rerun.json`, byte-identical to the
  frozen run except for wall-clock time).
- `config/` + `requirements.txt` — declared dependencies and pinned
  environment freezes (see also `config/ENVIRONMENT.md`).

## Reproduce

Two tiers — check which one a script belongs to before running it.

**Tier 1 — offline, from the frozen artefacts (no network, no raw data).**
These scripts consume only `data/processed/` and `reports/` and recompute the
paper's pooled statistics: `panel_ad_pool.py` (Figure 1, primary model), `R12_model_rows.py` (Figure 1,
all three model families, reproduced offline), `R13_table2_deltas.py` (Table 1),
`panel_delta.py` (`--model rf` and `--model gnn` produce the other two panels),
`R1_gate_sweep.py` (Table 2), `fig_gate_tradeoff.py` (Figure 5),
`E8_combined_report.py` and `fig_metric_breadth.py` (Figure 4),
`fig_similarity_bins.py` (Figure 3), `fig_ad_collapse.py` (Figure 1),
`R10_calibrated_gate.py` (Table 6, §3.8),
`R11_between_publication_channel.py` (§3.4's between-publication channel),
`R5_predictive_subgroup.py`, `R8_table7_uq_ci.py`, `E7a_dBC.py`,
`si_table_s2.py` (SI Table S2), `ad_mechanism.py` and
`ad_mechanism_deep.py` (§3.1, §3.4), `E1_matched_composition.py`
(§3.6), `E4_group_means.py` (Table 3), `E7_permutation.py`, `E7a_clustered_bootstrap.py`
(§2.7), `E11b_fine_bins.py` (Figure 3),
`si_table_s1.py` (SI Table S1; `--check <supplement markdown>`
verifies all 39 rows), `fig_toc.py`, and `manuscript_audit.py`.
`scripts/number_lock.py` binds every two-to-four-decimal number in the
manuscript and supplement to a value in a frozen artifact and checks them:
`--build` refreshes `config/number_lock.json`, a bare run checks, and
`--selftest` corrupts 300 bound digits and confirms every one is caught. Two
limits are worth knowing. The protection against a mistyped digit comes from
exact context matching, so any prose edit near a number needs a `--build`
refresh. And most bound values are rendered identically by more than one
artifact path, so the automatic choice of source path is often arbitrary: the
lock reliably catches a changed number, but cannot guarantee it is watching the
path a given claim truly came from.

Five producers take `--check`, which re-renders their frozen `.md` report from
their frozen `.json` and diffs it, so the prose in a frozen report can be
verified without repeating the computation: `E1_matched_composition.py`,
`E7_permutation.py`, `E11_neighbor_stratified.py`, `R10_calibrated_gate.py`,
and `R11_between_publication_channel.py`.
`scripts/build_pdfs.py` builds the submission PDFs into `docs/`.

**Tier 2 — refit experiments (need `data/raw/chembl/`, ~286 MB, not shipped).**
Scripts that (re)construct evaluation cells or refit models call
`document_split_matched.build()`, which reads the raw per-target ChEMBL
extracts: the E2b/E3/E5/E5b/E6/E6d/E8b experiments (and their `_full`
variants), `R2_S_shares.py`, `R3_provenance_full.py`,
`R3b_provenance_percompound_full.py`, the `R4*` per-compound decompositions,
`R6_centering_restricted.py`, `R7_prune_fractions.py`,
`R9_conditionB_overlap_audit.py`, `ad_metric_breadth_producer.py`,
`cluster_vs_doc.py`, `cut_sensitivity.py`,
`fig_neighbor_provenance.py`, `panel_ad.py`, and the model-fitting scripts.
**Without `data/raw/chembl/` most of these do not fail loudly:** several catch
per-target exceptions and go on to write an empty or NaN artifact over the
frozen one. Run them on a copy, never on a checkout you care about.
To run them, first repopulate the raw extracts with
`python scripts/fetch_panel.py` (network; ChEMBL is a living database, so a
fresh fetch reproduces the *pipeline*, not bit-identical frozen numbers — the
frozen numbers are backed by Tier 1 plus the shipped `reports/`). Two
caveats: run Tier 2 on a copy or branch, because these scripts write into
`reports/` and `data/processed/` in place; and the shipped
`reports/target_registry.json` lists 49 targets. The 39-target panel is the
subset that met the data requirements of §2.1 (equivalently, the keys of
`reports/panel_matched_lgbm.json`): 29 kinases and 10 non-kinases (ACHE,
ALOX5, COX2, DPP4, ERALPHA, FXA, GR, MAOA, PDE5A, THROMBIN). The 10
non-panel registry entries are exploratory and are *not* simply the
non-kinases — they are 4 kinases (CDK2, CK2A1, ERK1, PLK1) and 6 non-kinases
(ACE, ADRB2, AR, CA2, HMGCR, PPARG).

`explore_affinity.py` (the Ki/IC50 comparison cited in §2.1 of the paper)
additionally reads raw BindingDB extracts; its frozen output
(`reports/affinity_comparison.md`) ships, so the claim is checkable without
re-running it.

**From-raw pipeline order:** `target_registry.py` → `fetch_panel.py` →
curation inside `document_split_matched.build()` (assay standardisation →
confidence filter → aggregation). There is no standalone curation *entry
point*, but the curation code itself is not inside `build()`: it lives in
`scripts/assay_control.py` (`load_chembl`, `standardize_measurements`,
`rung_mask` — the assay-rung definitions, including the `eq_valid_conf9_biochem_wt`
rung the paper uses) and `scripts/document_decomposition.py`, both of which
`document_split_matched` imports. Both are prototype-era scripts that still
default to BTK and carry unused BindingDB branches; they are nonetheless
load-bearing for every Tier-2 run. There is no other curation entry
point in this repository.
Then → `document_split_panel.py --model lgbm`
(then `--model rf`) and `document_split_gnn.py` (requires chemprop; honours
the `CHEMPROP` environment variable) → `panel_ad.py` → the Tier-2 analyses →
`build_pdfs.py`.

Environment: Python 3.11; `pip install -r requirements.txt` declares the
direct dependencies of the released scripts (core analysis plus PDF build; the
GNN arm's chemprop is pinned in `config/requirements-admet.txt`). For a
byte-exact rebuild of the environment the frozen artifacts were produced in,
use the complete freeze `config/requirements-core.txt` instead; it also carries
vestigial MD/docking pins from the prototype era, flagged in its header. There
is no `pyproject.toml` — scripts add `src/` to `sys.path` themselves. Details
in `config/ENVIRONMENT.md`. Seeds are fixed (42/43); fits are deterministic.

## Licence

MIT (code and documents). Data derived from ChEMBL (CC BY-SA 3.0); see the
source database for its terms.
