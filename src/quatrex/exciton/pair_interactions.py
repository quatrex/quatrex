# Copyright 2023-2024 ETH Zurich and the QuaTrEx authors. All rights reserved.

import numba as nb
import numpy as np


@nb.njit(parallel=True, fastmath=True)
def pair_basis_to_onebody_basis(
    row: np.ndarray,
    col: np.ndarray,
    G_row: np.ndarray,
    G_col: np.ndarray,
    dense: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    nnz = row.shape[0]
    ik = np.zeros(nnz, dtype=np.uint32)
    Lj = np.zeros(nnz, dtype=np.uint32)
    for inz in range(nnz):
        ij = row[inz]
        kL = col[inz]
        i = G_row[ij]
        j = G_col[ij]
        k = G_row[kL]
        L = G_col[kL]
        ik[inz] = dense[i, k]
        Lj[inz] = dense[L, j]
    return ik, Lj


@nb.njit(parallel=True, fastmath=True)
def pair_basis_sparsity(
    row: np.ndarray, col: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Computes the sparsity pattern for a pair-interaction matrix A(a,b,c,d) flattened
    into a COO matrix by combining first two and last two index.

    Parameters
    ----------
    row : np.ndarray
        The row indices of the non-zero elements of the interaction matrix.
    col : np.ndarray
        The column indices of the non-zero elements of the interaction matrix.
    mask : np.ndarray
        Dense boolean mask that is True where the interaction matrix
        has a non-zero element.

    Returns
    -------
    NDArray
        The pair-interaction operator sparsity pattern.

    """
    nnz = row.shape[0]
    dense_pair = np.zeros((nnz, nnz), dtype=np.bool_)
    for i, (a, b) in enumerate(zip(row, col)):
        for j, (c, d) in enumerate(zip(row, col)):
            dense_pair[i, j] = mask[a, c] and mask[b, d]
    return dense_pair
