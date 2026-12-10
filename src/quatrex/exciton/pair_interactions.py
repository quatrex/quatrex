# Copyright 2023-2026 ETH Zurich and the QuaTrEx authors. All rights reserved.
"""Index helpers for the pair (two-particle) basis of the exciton solver.

The pair basis is the set of non-zero elements $(i, j)$ of the one-body
matrices. A pair matrix element between the pairs $(i, j)$ and $(k, l)$
is a product of two one-body elements,

$$
L^0_{(ij),(kl)} = G_{ik} \\, G_{lj},
$$

so it is only non-zero if both $(i, k)$ and $(j, l)$ are non-zero
elements of the one-body matrices.

All the helpers work on the non-zero elements only, i.e. their cost
scales with the number of non-zero elements of the pair matrix and not
with the square of the size of the pair basis.

"""

import numba as nb
import numpy as np


def _index_type(size: int) -> type:
    """Returns the smallest signed integer type that can index `size`."""
    return np.int32 if size < 2**31 else np.int64


def onebody_lookup(
    row: np.ndarray, col: np.ndarray, num_sites: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a lookup from one-body matrix indices to data positions.

    This is a CSR-like structure: the non-zero columns of row `i` are
    `indices[indptr[i] : indptr[i + 1]]`, in ascending order, and
    `positions` holds where each of these elements sits in the given
    `row` and `col` arrays.

    Parameters
    ----------
    row : np.ndarray
        The row indices of the non-zero elements of the one-body matrix.
    col : np.ndarray
        The column indices of the non-zero elements of the one-body
        matrix.
    num_sites : int
        The size of the one-body matrix.

    Returns
    -------
    indptr : np.ndarray
        The row pointers.
    indices : np.ndarray
        The column indices, sorted within each row.
    positions : np.ndarray
        The position of each element in the `row` and `col` arrays.

    """
    row = np.asarray(row)
    col = np.asarray(col)
    order = np.lexsort((col, row))
    sorted_row = row[order]
    indices = col[order].astype(np.int64)
    if np.any((indices[1:] == indices[:-1]) & (sorted_row[1:] == sorted_row[:-1])):
        raise ValueError("The one-body matrix has duplicate elements.")
    indptr = np.zeros(num_sites + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(row, minlength=num_sites))
    return indptr, indices, order.astype(np.int64)


@nb.njit(inline="always")
def _find(indptr: np.ndarray, indices: np.ndarray, i: int, j: int) -> int:
    """Finds the element (i, j) in the lookup, returns -1 if missing."""
    low = indptr[i]
    high = indptr[i + 1]
    while low < high:
        mid = (low + high) // 2
        if indices[mid] < j:
            low = mid + 1
        else:
            high = mid
    if low < indptr[i + 1] and indices[low] == j:
        return low
    return -1


@nb.njit(parallel=True)
def lookup_positions(
    indptr: np.ndarray,
    indices: np.ndarray,
    positions: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    """Looks up the data positions of one-body matrix elements.

    Parameters
    ----------
    indptr, indices : np.ndarray
        The lookup structure, see `onebody_lookup`.
    positions : np.ndarray
        The data position of each element of the lookup.
    rows : np.ndarray
        The row indices of the requested elements.
    cols : np.ndarray
        The column indices of the requested elements.

    Returns
    -------
    np.ndarray
        The data positions of the requested elements, -1 where the
        element is not a non-zero element of the one-body matrix.

    """
    out = np.empty(rows.shape[0], dtype=np.int64)
    for n in nb.prange(rows.shape[0]):
        found = _find(indptr, indices, rows[n], cols[n])
        if found >= 0:
            out[n] = positions[found]
        else:
            out[n] = -1
    return out


@nb.njit(parallel=True)
def _count_pair_elements(row, col, indptr, indices):
    """Counts the non-zero elements of each row of the pair matrix."""
    num_pairs = row.shape[0]
    counts = np.zeros(num_pairs, dtype=np.int64)
    for p in nb.prange(num_pairs):
        a = row[p]
        b = col[p]
        count = 0
        for m in range(indptr[a], indptr[a + 1]):
            c = indices[m]
            for n in range(indptr[b], indptr[b + 1]):
                if _find(indptr, indices, c, indices[n]) >= 0:
                    count += 1
        counts[p] = count
    return counts


@nb.njit(parallel=True)
def _fill_pair_elements(
    row, col, indptr, indices, positions, offsets, out_row, out_col
):
    """Fills in the non-zero elements of each row of the pair matrix."""
    for p in nb.prange(row.shape[0]):
        a = row[p]
        b = col[p]
        start = offsets[p]
        end = offsets[p + 1]
        k = start
        for m in range(indptr[a], indptr[a + 1]):
            c = indices[m]
            for n in range(indptr[b], indptr[b + 1]):
                found = _find(indptr, indices, c, indices[n])
                if found >= 0:
                    out_col[k] = positions[found]
                    k += 1
        out_row[start:end] = p
        out_col[start:end] = np.sort(out_col[start:end])


def pair_basis_sparsity(
    row: np.ndarray,
    col: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the sparsity pattern of a pair matrix.

    The pair matrix A(a,b,c,d) is flattened by combining the first two
    and the last two indices. The element between the pairs $(a, b)$ and
    $(c, d)$ is non-zero if both $(a, c)$ and $(b, d)$ are non-zero
    elements of the one-body matrix.

    For each pair $(a, b)$, the candidates are found from the neighbours
    $c$ of $a$ and $d$ of $b$, so no dense intermediate is needed.

    Parameters
    ----------
    row : np.ndarray
        The row indices of the pairs, i.e. of the non-zero elements of
        the one-body matrix in the ordering of the pair basis.
    col : np.ndarray
        The column indices of the pairs.
    indptr, indices : np.ndarray
        The lookup structure of the one-body matrix, see
        `onebody_lookup`.
    positions : np.ndarray
        The position in the pair basis of each element of the lookup.

    Returns
    -------
    pair_row : np.ndarray
        The row indices of the non-zero elements of the pair matrix.
    pair_col : np.ndarray
        The column indices of the non-zero elements of the pair matrix.
        The elements are sorted by row and then by column.

    """
    row = np.asarray(row)
    col = np.asarray(col)

    counts = _count_pair_elements(row, col, indptr, indices)
    offsets = np.zeros(row.size + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)

    index_type = _index_type(row.size)
    pair_row = np.empty(offsets[-1], dtype=index_type)
    pair_col = np.empty(offsets[-1], dtype=index_type)
    _fill_pair_elements(
        row, col, indptr, indices, positions, offsets, pair_row, pair_col
    )

    return pair_row, pair_col


@nb.njit(parallel=True)
def _fill_onebody_positions(
    pair_row, pair_col, row, col, indptr, indices, positions, out_ik, out_lj
):
    """Fills in the positions of the two factors of each pair element."""
    for inz in nb.prange(pair_row.shape[0]):
        ij = pair_row[inz]
        kl = pair_col[inz]
        found = _find(indptr, indices, row[ij], row[kl])
        if found >= 0:
            out_ik[inz] = positions[found]
        else:
            out_ik[inz] = -1
        found = _find(indptr, indices, col[kl], col[ij])
        if found >= 0:
            out_lj[inz] = positions[found]
        else:
            out_lj[inz] = -1


def pair_basis_to_onebody_basis(
    pair_row: np.ndarray,
    pair_col: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Maps the elements of a pair matrix to their one-body factors.

    The pair matrix element between the pairs $(i, j)$ and $(k, l)$ is
    the product of the one-body elements $(i, k)$ and $(l, j)$.

    Parameters
    ----------
    pair_row : np.ndarray
        The row indices of the non-zero elements of the pair matrix.
    pair_col : np.ndarray
        The column indices of the non-zero elements of the pair matrix.
    row : np.ndarray
        The row indices of the pairs, in the ordering of the pair basis.
    col : np.ndarray
        The column indices of the pairs.
    indptr, indices : np.ndarray
        The lookup structure of the one-body matrix, see
        `onebody_lookup`.
    positions : np.ndarray
        The position in the one-body data of each element of the
        lookup. This does not have to be the ordering of the pair
        basis.

    Returns
    -------
    ik : np.ndarray
        The position of the element $(i, k)$ in the one-body data, for
        each non-zero element of the pair matrix.
    lj : np.ndarray
        The position of the element $(l, j)$ in the one-body data.

    Raises
    ------
    ValueError
        If one of the factors is not a non-zero element of the one-body
        matrix. This happens for the $(l, j)$ factor if the sparsity
        pattern of the one-body matrix is not structurally symmetric.

    """
    pair_row = np.asarray(pair_row)
    pair_col = np.asarray(pair_col)
    row = np.asarray(row)
    col = np.asarray(col)

    index_type = _index_type(row.size)
    ik = np.empty(pair_row.size, dtype=index_type)
    lj = np.empty(pair_row.size, dtype=index_type)
    _fill_onebody_positions(
        pair_row, pair_col, row, col, indptr, indices, positions, ik, lj
    )

    if ik.size and (ik.min() < 0 or lj.min() < 0):
        raise ValueError(
            "A factor of a pair matrix element is not in the one-body matrix. "
            "The one-body sparsity pattern has to be structurally symmetric."
        )
    return ik, lj


@nb.njit
def row_extents(
    row: np.ndarray, col: np.ndarray, size: int, offset: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the first and last non-zero column of each row.

    Parameters
    ----------
    row : np.ndarray
        The row indices of the non-zero elements.
    col : np.ndarray
        The column indices of the non-zero elements.
    size : int
        The size of the matrix, without the leading `offset` rows and
        columns.
    offset : int, optional
        The number of leading rows and columns to skip, by default 0.

    Returns
    -------
    first : np.ndarray
        The first non-zero column of each row, the row index itself for
        empty rows.
    last : np.ndarray
        The last non-zero column of each row.

    """
    first = np.arange(size)
    last = np.arange(size)
    for n in range(row.shape[0]):
        i = row[n] - offset
        j = col[n] - offset
        if i >= 0 and j >= 0:
            first[i] = min(first[i], j)
            last[i] = max(last[i], j)
    return first, last


@nb.njit
def smallest_block_size(first: np.ndarray, last: np.ndarray) -> int:
    """Determines the smallest block size of a block-tridiagonal matrix.

    Parameters
    ----------
    first : np.ndarray
        The first non-zero column of each row.
    last : np.ndarray
        The last non-zero column of each row.

    Returns
    -------
    int
        The smallest uniform block size for which all the non-zero
        elements are in the diagonal or the first off-diagonal blocks.

    """
    size = first.shape[0]
    bandwidth = 0
    for i in range(size):
        bandwidth = max(bandwidth, i - first[i], last[i] - i)

    # NOTE: A block-tridiagonal matrix with block size b has a bandwidth
    # of at most 2b - 1, which gives the lower bound. A block size equal
    # to the bandwidth always works, so the search terminates.
    block_size = max(1, (bandwidth + 2) // 2)
    while True:
        is_block_tridiagonal = True
        for i in range(size):
            block = i // block_size
            if first[i] // block_size < block - 1 or last[i] // block_size > block + 1:
                is_block_tridiagonal = False
                break
        if is_block_tridiagonal:
            return block_size
        block_size += 1
