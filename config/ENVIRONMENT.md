# Environment and reproducibility

All versions pinned as of **2026-11-14**.

## Core environment (`.venv`)

```bash
uv venv --python 3.11
uv pip install -r requirements.txt            # declared direct dependencies
# or, for a byte-exact rebuild of the environment used for the frozen
# artifacts (a complete pip freeze):
uv pip install -r config/requirements-core.txt
```

The repository ships no `pyproject.toml`; `scripts/` add `src/` to `sys.path`
themselves, so `btkml` is imported without being installed as a package.

| Package | Version |
|---|---|
| Python | 3.11.15 |
| RDKit | 2026.03.6 |
| LightGBM | 4.7.0 |
| pandas | 3.1.1 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| matplotlib | 3.11.2 |
| pyyaml | 6.0.3 |
| tqdm | 4.70.1 |
| joblib | 1.6.0 |

macOS note: LightGBM needs `brew install libomp`.

<!-- The ADMET, TDC, and docking environments below belong to the prototype-era
pipelines now in archive/ (the GNN arm is the exception: chemprop lives in the
ADMET environment's lockfile, config/requirements-admet.txt). They are kept for
history and do not affect the released analyses. -->

## ADMET environment (`.venv-admet`) [archive-era; chemprop pin still used]

```bash
uv venv .venv-admet --python 3.11
uv pip install --python .venv-admet/bin/python -r config/requirements-admet.txt
```

| Package | Version |
|---|---|
| admet-ai | 2.0.1 |
| torch | 2.15.0 |
| RDKit | 2026.03.6 (same as core) |

## TDC environment (retired)

No released analysis uses it; its lockfile has been moved to
`archive/config/requirements-tdc.txt` with the rest of the prototype-era
material.

## Docking environment (micromamba `docking`)

```bash
brew install micromamba
micromamba create -y -n docking -c conda-forge vina smina openbabel plip
```

| Tool | Version |
|---|---|
| AutoDock Vina | 1.2.5 |
| Smina | 2020.12.10 |
| OpenBabel | 3.1.1 (CLI reports 3.1.0) |
| PLIP | 3.0.1 |

## Lockfiles

- `config/requirements-core.txt` — core analysis environment (complete freeze;
  includes vestigial MD/docking pins, flagged in the file's header)
- `config/requirements-admet.txt` — the prototype-era ADMET environment, kept
  because the chemprop pin used by the GNN arm lives in it
- `archive/config/requirements-tdc.txt` — retired, unused by any released
  analysis

## Fingerprint consistency

The potency AD and the ADMET AD use the **same RDKit version (2026.03.6)** and the same
Morgan generator settings (radius 2, 2048 bits), so their Tanimoto values are comparable.

## RDKit pin

RDKit is pinned to **2026.03.6**. The 2026.9.x build was rejected because
`Chem.MurckoDecompose(Chem.MolFromSmiles("c1ccccc1"))` raises `RuntimeError: bad any cast`
(reproduced on this machine).

## Seeds

`RANDOM_SEED = 42` (`src/btkml/config.py`). Splits, decoy sampling, bootstrap, and model
random states are seeded. Vina uses `--seed 42` and `--exhaustiveness 8` for the in-domain
run.
