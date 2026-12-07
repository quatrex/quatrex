# Copyright 2023-2024 ETH Zurich and the QuaTrEx authors. All rights reserved.

import numba as nb
import numpy as np

from qttools.comm import comm


@nb.njit(parallel=True, fastmath=True)
def compute_cross_product_indices(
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
def compute_pair_sparsity_pattern(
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


@nb.njit(parallel=True, fastmath=True)
def compute_pair_sparsity_pattern_distributed(
    rows: np.ndarray, cols: np.ndarray, nnz_section_offsets: np.ndarray
) -> np.ndarray:
    """Computes the sparsity pattern for a pair-interaction matrix A(a,b,c,d) flattened
    into a COO matrix by combining first two and last two index.

    Parameters
    ----------
    rows : NDArray
       The rows of the interaction matrix.
    cols : NDArray
       The columns of the interaction matrix.
    nnz_section_offsets : NDArray[int]
       Offsets of the sections in the global data array.
    Returns
    -------
    NDArray
       The part of pair-interaction operator sparsity that is assigned to this rank
    """
    nnz = rows.shape[0]
    local_nnz = nnz_section_offsets[comm.rank + 1] - nnz_section_offsets[comm.rank]
    dense_pair = np.zeros((local_nnz, nnz), dtype=np.bool)
    offset = nnz_section_offsets[comm.rank]
    for i in range(offset, offset + local_nnz):
        ii = i - offset
        for j in range(nnz):
            a = rows[i]
            b = cols[i]
            c = rows[j]
            d = rows[j]
            ind1 = np.where((rows == a) & (cols == c))[0]
            ind2 = np.where((rows == b) & (cols == d))[0]
            ind3 = np.where((rows == a) & (cols == d))[0]
            ind4 = np.where((rows == b) & (cols == c))[0]
            dense_pair[ii, j] = (
                ind1.size > 0 and ind2.size > 0 and ind3.size > 0 and ind4.size > 0
            )
    return dense_pair


def compute_pair_sparsity_pattern_list(
    rows: np.ndarray,
    cols: np.ndarray,
) -> tuple:
    """Computes the sparsity pattern for a pair-interaction matrix A(a,b,c,d) flattened
    into a COO matrix by combining first two and last two index.

    Parameters
    ----------
    rows : NDArray
       The rows of the interaction matrix.
    cols : NDArray
       The columns of the interaction matrix.
    Returns
    -------
    NDArray
       The pair-interaction operator sparsity pattern in rows and cols.

    """
    pair_cols = []
    pair_rows = []
    for i, (a, b) in enumerate(zip(rows, cols)):
        for j, (c, d) in enumerate(zip(rows, cols)):
            ind1 = np.where((rows == a) & (cols == c))[0]
            ind2 = np.where((rows == b) & (cols == d))[0]
            ind3 = np.where((rows == a) & (cols == d))[0]
            ind4 = np.where((rows == b) & (cols == c))[0]
            if ind1.size > 0 and ind2.size > 0 and ind3.size > 0 and ind4.size > 0:
                pair_cols.append(i)
                pair_rows.append(j)

    return (np.array(pair_rows), np.array(pair_cols))
