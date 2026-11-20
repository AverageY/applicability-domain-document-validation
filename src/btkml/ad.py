"""Applicability domain via max Tanimoto similarity to the training set."""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")


def fingerprint_matrix(smiles, radius: int = 2, n_bits: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    mat = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            mat[i] = gen.GetFingerprintAsNumPy(mol)
    return mat, mat.sum(axis=1).astype(np.float32)


def max_tanimoto(query: np.ndarray, q_sum: np.ndarray, ref: np.ndarray,
                 r_sum: np.ndarray, chunk: int = 500) -> np.ndarray:
    out = np.zeros(len(query), dtype=np.float32)
    ref32 = ref.astype(np.float32)
    for i in range(0, len(query), chunk):
        q = query[i:i + chunk].astype(np.float32)
        inter = q @ ref32.T
        denom = q_sum[i:i + chunk, None] + r_sum[None, :] - inter
        out[i:i + chunk] = (inter / np.maximum(denom, 1e-6)).max(axis=1)
    return out


def similarity_to_reference(query_smiles, ref_matrix: np.ndarray, ref_sums: np.ndarray,
                            radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    q_mat, q_sums = fingerprint_matrix(query_smiles, radius=radius, n_bits=n_bits)
    return max_tanimoto(q_mat, q_sums, ref_matrix, ref_sums)
