"""Molecular featurisation: Morgan fingerprints, MACCS keys, RDKit descriptors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

DESCRIPTOR_COLUMNS = [
    "mw", "logp", "tpsa", "hbd", "hba", "rotb",
    "rings", "aromatic_rings", "heavy_atoms", "fraction_csp3",
]


def _mols(smiles: list[str]) -> list:
    return [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in smiles]


def make_features(df: pd.DataFrame, radii: tuple[int, ...] = (2, 3),
                  n_bits: int = 2048, use_maccs: bool = True,
                  use_descriptors: bool = True) -> tuple[np.ndarray, list[str]]:
    """Return a dense float32 matrix and feature names."""
    smiles = df["smiles"].tolist()
    mols = _mols(smiles)
    blocks: list[np.ndarray] = []
    names: list[str] = []

    for radius in radii:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        block = np.zeros((len(smiles), n_bits), dtype=np.uint8)
        for i, mol in enumerate(mols):
            if mol is not None:
                block[i] = gen.GetFingerprintAsNumPy(mol)
        blocks.append(block)
        names += [f"ecfp{2 * radius}_{j}" for j in range(n_bits)]

    if use_maccs:
        block = np.zeros((len(smiles), 167), dtype=np.uint8)
        for i, mol in enumerate(mols):
            if mol is not None:
                bits = MACCSkeys.GenMACCSKeys(mol).ToBitString()
                block[i] = np.frombuffer(bits.encode("ascii"), dtype=np.uint8) - 48
        blocks.append(block)
        names += [f"maccs_{j}" for j in range(167)]

    if use_descriptors:
        cols = [c for c in DESCRIPTOR_COLUMNS if c in df.columns]
        blocks.append(df[cols].to_numpy(dtype=np.float32))
        names += cols

    X = np.concatenate([b.astype(np.float32) for b in blocks], axis=1)
    return X, names
