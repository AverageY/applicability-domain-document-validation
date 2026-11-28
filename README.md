# Why Applicability Domains Pass Conventional Validation: Close-Neighbour Provenance

Code, curated inputs, saved outputs and analysis reports for the manuscript (Kumar
& Anjani, 2026). The result values in the manuscript and its Supporting
Information are filled in from the saved files in `reports/`, and some settings
are read from the code. Three values are set by hand. Settings and values from
other studies can also be typed into the text. The raw ChEMBL downloads are not
included.

## Contents

- `docs/` — the built submission PDFs: `manuscript_v6.pdf`, `manuscript_supplement_v6.pdf` and `preprint_chemrxiv.pdf` (manuscript and SI
  combined). The markdown sources and figure files they are built from are kept
  outside the published tree, so this folder holds the paper as readers see it.
- `scripts/` — the active pipeline: panel construction, models, AD analyses,
  every experiment cited in the paper, the full-panel variants (`*_full.py`),
  SI table producers, figures, PDF build.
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
- `reports/E8_metric_method_breadth.md` backs SI Figure S2 and Table S5, rebuilt
  from the full 39-target panel and the corrected out-of-fold conformal score;
  the `conformal_width` rows inside `reports/E8b_model_scores*.json/.md` are
  superseded (in-sample difficulty model) and carry a banner saying so.
- `reports/R3b_provenance_percompound_full.json` — per-compound neighbour
  provenance at full (uncapped) training size, the source of the full-pool shares
  in SI S5.1. The older `R3_provenance_full_size.json` measures this under a
  publication-level definition that `R4_percompound.py` replaces, and is kept
  only for continuity. Its values are not comparable to the paper's.
- `reports/R9_condition_B_overlap_audit.json` — the two residual
  measurement-level overlaps in condition B, panel-wide (SI S4.6).
- `reports/` — the saved analysis files (JSON and MD) used by the manuscript,
  including the full-panel reruns (`*_full.json`). Some files use the numbering of
  an earlier draft; see "Older numbering in saved reports" below.
- `config/` + `requirements.txt` — declared dependencies and pinned
  environment freezes (see also `config/ENVIRONMENT.md`).

## Reproduce

Two tiers — check which one a script belongs to before running it.

**Tier 1 — offline (no network, no raw data).** These scripts need only files in
`data/processed/` and `reports/`. Each was run on a copy without `data/raw/`, and
none opened a raw file or used the network. Most write into `reports/` in place,
so run them on a copy. Scripts that draw figures save them in
`_local/manuscript_src/`, which is not shipped; create that folder first.

| In the paper | Scripts |
|---|---|
| Figure 1 | `fig_ad_collapse.py`, from `R12_model_rows.py` (all three models); `panel_ad_pool.py` (primary model, pooled) |
| Figure 2 | `fig_neighbor_provenance.py` (Tier 2) |
| Figure 3 | `fig_gate_tradeoff.py` (`--plot-only` redraws from the saved results) |
| Table 1 | `R13_table2_deltas.py`, from `E7a_dBC.py` and `manuscript_audit.py` |
| Table 2 | `manuscript_audit.py`, `R12_model_rows.py`, `R13_table2_deltas.py`, `R17_orphan_descriptives.py`, `R28_journal_matched.py`, `R42_cut_c_intervals.py`, `R44_model_paired_drops.py`; in Tier 2: `cut_sensitivity.py`, `R20_prune_reinstatement.py`, `R25_multiseed_B.py`, `R26_journal_only.py`, `R27_clean_B_labels.py`, `R41_noise_copies.py` |
| Table 3 | `R13_table2_deltas.py`, `R17_orphan_descriptives.py`; in Tier 2: `E3_cell_S_audit.py`, `R2_S_shares.py`, `R31_removal_test_counts.py` |
| Table 4 | `R10_calibrated_gate.py` |
| SI Table S1 | `si_table_s1.py` |
| SI Table S2 | `panel_ad_pool.py`, `R12_model_rows.py` |
| SI Table S3 | `si_table_s2.py` |
| SI Table S4 | `E4_group_means.py`, `R32_group_level_checks.py` |
| SI Figure S1 | `fig_similarity_bins.py` |
| SI Figure S2 and Table S5 | `fig_metric_breadth.py`, from `ad_metric_breadth_producer.py` (Tier 2) and `R8_table7_uq_ci.py` |
| SI Table S6 | `R1_gate_sweep.py`, `manuscript_audit.py` |

Other Tier 1 scripts: `E1_matched_composition.py`, `E7_permutation.py`,
`E7a_clustered_bootstrap.py`, `E8_combined_report.py`,
`E11_neighbor_stratified.py`, `E11b_fine_bins.py`, `ad_mechanism.py`,
`ad_mechanism_deep.py`, `panel_delta.py` (`--model rf` and `--model gnn` give the
other two panels), `fig_toc.py`, `claim_lock.py`,
`R11_between_publication_channel.py`, `R14_bin_decomposition.py`,
`R15_oracle_centering.py`, `R17_orphan_descriptives.py`,
`R20b_reinstated_summary.py`, `R24_resampling_diagnostics.py` (several minutes),
`R28_journal_matched.py`, `R33_bins_within_target.py`, `R34_forest_vs_ad.py`,
`R35_descriptor_drops.py`, `R36_text_claim_checks.py`,
`R37_below_line_ranges.py`, `R38_gate_checks.py`, `R42_cut_c_intervals.py`,
`R44_model_paired_drops.py`, `R45_matching_draws.py` (several minutes),
`R47_missing_intervals.py` and `R48_review_checks.py`.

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

`number_lock.py` and `fill_placeholders.py` need the manuscript and SI markdown,
which are not shipped, so they cannot be run from this repository alone.
`claim_lock.py` can.

Nine scripts take `--check`, which re-renders a saved `.md` report from its saved
`.json` and compares them, without repeating the computation:
`E1_matched_composition.py`, `E7_permutation.py`, `E11_neighbor_stratified.py`,
`R10_calibrated_gate.py`, `R11_between_publication_channel.py`,
`R12_model_rows.py`, `R13_table2_deltas.py`, `fig_gate_tradeoff.py` and
`fig_similarity_bins.py`. In `si_table_s1.py` and `si_table_s2.py`, `--check`
instead compares a table with the SI markdown, which is not shipped.
`scripts/build_pdfs.py` builds the submission PDFs into `docs/`.

**Tier 2 — needs `data/raw/chembl/` (~286 MB, not shipped).** Most of these
rebuild evaluation cells or refit models, many through
`document_split_matched.build()`, which reads the raw per-target ChEMBL
extracts: the E2b/E3/E5/E5b/E6/E6d/E8b experiments (and their `_full`
variants), `R2_S_shares.py`, `R3_provenance_full.py`,
`R3b_provenance_percompound_full.py`, the `R4*` per-compound decompositions,
`R6_centering_restricted.py`, `R7_prune_fractions.py`,
`R9_conditionB_overlap_audit.py`, `R20_prune_reinstatement.py`,
`R21_split_provenance.py`, `R22_descriptor_ad.py`, `R23_document_types.py`,
`R25_multiseed_B.py`, `R26_journal_only.py`, `R27_clean_B_labels.py`,
`R29_S2_equal_size.py`, `R30_seed_pool_sizes.py`,
`R31_removal_test_counts.py`, `R39_old_molecule_exclusion.py`,
`R41_noise_copies.py`, `ad_metric_breadth_producer.py`, `cluster_vs_doc.py`,
`cut_sensitivity.py`, `fig_neighbor_provenance.py`, `panel_ad.py`, and the
model-fitting scripts.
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
(ACE, ADRB2, AR, CA2, HMGCR, PPARG). AR was never downloaded, because its target
lookup got no response. `R46_data_notes.py` (Tier 2) lists why each of the other
nine did not qualify, and checks how ties in a molecule's publication are broken.

`explore_affinity.py` is an early Ki/IC50 comparison, and the paper uses none of
its numbers. It does not use the ChEMBL relation field, so ChEMBL values reported
as above or below a limit are treated as exact. It reads raw BindingDB extracts
and ChEMBL data from the network. Its saved output is
`reports/affinity_comparison.md`.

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
in `config/ENVIRONMENT.md`.

**Seeds.** The primary splits use seed 42. Rows held out from training use seed 43
for LightGBM and seed 42 for the GNN. The split-conformal score uses seed 43 for
its calibration split and 4242 for its folds. Condition B was also repeated at
seeds 43 and 44. The random matches of SI S5.6 are repeated with seeds 0 to 999.
SI S2.5, S4.5, S5.6 and S6.1 give the details. The GNN training script
sets no seed, so a rerun of the GNN can give different predictions.

## Tests no longer in the paper

The paper no longer uses three noise tests: simulated publication offsets, centred
labels, and labels from other publications. Their code and saved reports remain
(`E6_noise_floor.py`, `E6d_necessity.py`, `R6_centering_restricted.py`). The
paper's noise levels now come from `R41_noise_copies.py`. The offset simulation
assigns offsets in the order of a Python set, so the same seed may not give the
same result in another run.

## Older numbering in saved reports

Some saved reports, and some script docstrings, use table, figure and section
numbers from an earlier draft. Their current places are:

| Report in `reports/` | Label in the file | Current place |
|---|---|---|
| `E1_matched_composition.md` | §3.6 | §3.5 and SI S5.6 |
| `E8_metric_method_breadth.md` | Figure 4; Table S4 | SI Figure S2; SI Table S5 |
| `E8_metric_method_breadth.md` | Table 1 and Table S3 (primary intervals) | SI Table S2 |
| `R10_calibrated_gate.md` and `.json` | Table 9 | Figure 3 |
| `fig_gate_tradeoff.md` | Table 9 | Figure 3 |
| `fig_similarity_bins.md` | Table 6 | SI Figure S1 |
| `R12_model_rows.md` | Table 1 | Figure 1(a) and SI Table S2 |
| `R13_table2_deltas.md` and `.json` | Table 2 | Table 1 |
| `manuscript_audit.md` and `.json` | Table 2 | Table 1 |
| `manuscript_audit.md` | Table 1 | SI Table S2 |
| `manuscript_audit.md` | Table 5 (section A4) | no table in the current paper |
| `manuscript_audit.md` | §2.6 (section A5) | SI Table S6 |
| `E4_group_means.md` | Table 3 | an earlier draft's table; see the note in that file |

## Licence

MIT (code and documents). Data derived from ChEMBL (CC BY-SA 3.0); see the
source database for its terms.
