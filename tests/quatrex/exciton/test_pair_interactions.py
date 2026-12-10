# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.
"""Tests the pair-basis index helpers against dense references.

The pair basis of the two-particle (exciton) problem is the set of
non-zero elements $(i, j)$ of the single-particle matrices. A pair
matrix element between the pairs $(i, j)$ and $(k, l)$ is a product of
two single-particle elements,

$$
L^0_{(ij),(kl)} = G_{ik} \\, G_{lj},
$$

so the pair matrix is sparse as well. The helpers compute its sparsity
pattern and, for each of its non-zero elements, where to find the two
factors in the single-particle data.

"""

import numpy as np
import pytest

from quatrex.exciton.pair_interactions import (
    lookup_positions,
    onebody_lookup,
    pair_basis_sparsity,
    pair_basis_to_onebody_basis,
    row_extents,
    smallest_block_size,
)


def _banded_mask(num_sites: int, bandwidth: int) -> np.ndarray:
    """Returns a banded, structurally symmetric mask."""
    inds = np.arange(num_sites)
    return np.abs(inds[:, None] - inds[None, :]) <= bandwidth


def _random_mask(num_sites: int, density: float, symmetric: bool) -> np.ndarray:
    """Returns a random mask with a full diagonal."""
    rng = np.random.default_rng(num_sites)
    mask = rng.random((num_sites, num_sites)) < density
    if symmetric:
        mask = mask | mask.T
    np.fill_diagonal(mask, True)
    return mask


SYMMETRIC_MASKS = [
    pytest.param(_banded_mask(6, 1), id="banded-6-1"),
    pytest.param(_banded_mask(9, 3), id="banded-9-3"),
    pytest.param(_banded_mask(5, 4), id="dense-5"),
    pytest.param(np.eye(4, dtype=bool), id="diagonal-4"),
    pytest.param(_random_mask(10, 0.2, symmetric=True), id="random-symmetric-10"),
]

MASKS = SYMMETRIC_MASKS + [
    pytest.param(_random_mask(10, 0.2, symmetric=False), id="random-10"),
    pytest.param(np.triu(_banded_mask(8, 2)), id="upper-triangular-8-2"),
]

ORDERINGS = ["row-major", "arrowhead", "shuffled"]


def _order_elements(mask: np.ndarray, ordering: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns the non-zero elements of the mask in a given ordering.

    Parameters
    ----------
    mask : np.ndarray
        The dense mask of the single-particle matrix.
    ordering : str
        The ordering of the non-zero elements. "row-major" is the
        canonical COO ordering, "arrowhead" puts the diagonal elements
        first (as the exciton solver does), and "shuffled" is a random
        permutation.

    Returns
    -------
    row, col : np.ndarray
        The row and column indices of the non-zero elements.

    """
    row, col = np.nonzero(mask)
    if ordering == "row-major":
        return row, col
    if ordering == "arrowhead":
        perm = np.lexsort((row, row != col))
    elif ordering == "shuffled":
        perm = np.random.default_rng(0).permutation(row.size)
    else:
        raise ValueError(f"Unknown ordering: {ordering}")
    return row[perm], col[perm]


def _dense_pair_sparsity_pattern(
    row: np.ndarray, col: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Dense reference for the pair sparsity pattern.

    The pair element between $(a, b)$ and $(c, d)$ is non-zero if both
    $(a, c)$ and $(b, d)$ are non-zero elements of the single-particle
    matrix.

    """
    return mask[row[:, None], row[None, :]] & mask[col[:, None], col[None, :]]


def _pair_pattern(
    row: np.ndarray, col: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the pair sparsity pattern of a pair basis.

    Returns
    -------
    pattern : np.ndarray
        The dense pair sparsity pattern.
    pair_row, pair_col : np.ndarray
        The non-zero elements of the pair matrix, as returned.

    """
    lookup = onebody_lookup(row, col, mask.shape[0])
    pair_row, pair_col = pair_basis_sparsity(row, col, *lookup)
    pattern = np.zeros((row.size, row.size), dtype=bool)
    pattern[pair_row, pair_col] = True
    return pattern, pair_row, pair_col


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("ordering", ORDERINGS)
def test_onebody_lookup(mask: np.ndarray, ordering: str):
    """Tests the lookup from matrix indices to data positions."""
    num_sites = mask.shape[0]
    row, col = _order_elements(mask, ordering)

    indptr, indices, positions = onebody_lookup(row, col, num_sites)

    assert indptr.shape == (num_sites + 1,)
    assert np.array_equal(np.diff(indptr), mask.sum(axis=1))
    for i in range(num_sites):
        cols = indices[indptr[i] : indptr[i + 1]]
        assert np.array_equal(cols, np.nonzero(mask[i])[0])
        assert np.array_equal(row[positions[indptr[i] : indptr[i + 1]]], cols * 0 + i)
        assert np.array_equal(col[positions[indptr[i] : indptr[i + 1]]], cols)

    # Look up every element of the dense matrix.
    all_row, all_col = np.indices(mask.shape).reshape(2, -1)
    found = lookup_positions(indptr, indices, positions, all_row, all_col)
    reference = np.full(mask.shape, -1)
    reference[row, col] = np.arange(row.size)

    assert np.array_equal(found, reference[all_row, all_col])


def test_onebody_lookup_duplicates():
    """Tests that duplicate elements are rejected."""
    with pytest.raises(ValueError):
        onebody_lookup(np.array([0, 1, 1]), np.array([0, 1, 1]), 2)


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("ordering", ORDERINGS)
def test_pair_basis_sparsity(mask: np.ndarray, ordering: str):
    """Tests the pair sparsity pattern against a dense reference."""
    row, col = _order_elements(mask, ordering)

    pattern, pair_row, pair_col = _pair_pattern(row, col, mask)
    reference = _dense_pair_sparsity_pattern(row, col, mask)

    assert np.array_equal(pattern, reference)
    # No duplicates, and sorted by row and then by column.
    assert pair_row.size == reference.sum()
    assert np.array_equal(np.lexsort((pair_col, pair_row)), np.arange(pair_row.size))


@pytest.mark.parametrize("mask", SYMMETRIC_MASKS)
@pytest.mark.parametrize("ordering", ORDERINGS)
def test_pair_basis_sparsity_symmetric(mask: np.ndarray, ordering: str):
    """Tests that a symmetric mask gives a symmetric pair pattern."""
    row, col = _order_elements(mask, ordering)

    pattern, __, __ = _pair_pattern(row, col, mask)

    assert np.array_equal(pattern, pattern.T)
    # Every pair interacts with itself, since the diagonal is full.
    assert pattern.diagonal().all()


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_pair_basis_sparsity_first_element(ordering: str):
    """Tests that the element stored at position 0 is not dropped.

    Position 0 is a valid data position and must not be mistaken for a
    missing element.

    """
    mask = _banded_mask(6, 1)
    row, col = _order_elements(mask, ordering)

    pattern, __, __ = _pair_pattern(row, col, mask)

    # The pair elements that need the one-body element stored at
    # position 0, either as the first or as the second factor.
    first = (row[0], col[0])
    needs_first = ((row[:, None] == first[0]) & (row[None, :] == first[1])) | (
        (col[:, None] == first[0]) & (col[None, :] == first[1])
    )
    reference = _dense_pair_sparsity_pattern(row, col, mask)

    assert (reference & needs_first).any()
    assert np.array_equal(pattern & needs_first, reference & needs_first)


@pytest.mark.parametrize("mask", SYMMETRIC_MASKS)
@pytest.mark.parametrize("ordering", ORDERINGS)
def test_pair_basis_to_onebody_basis(mask: np.ndarray, ordering: str):
    """Tests the cross product indices against a dense pair matrix.

    The dense reference is $L^0_{(ij),(kl)} = A_{ik} B_{lj}$, built from
    two dense single-particle matrices with the given sparsity.

    """
    rng = np.random.default_rng(1)
    num_sites = mask.shape[0]
    row, col = _order_elements(mask, ordering)

    # Two different dense single-particle matrices with the sparsity
    # pattern of the mask, and their data in the given ordering.
    a = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)
    b = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)
    a_data = a[row, col]
    b_data = b[row, col]

    lookup = onebody_lookup(row, col, num_sites)
    pattern, pair_row, pair_col = _pair_pattern(row, col, mask)

    ik, lj = pair_basis_to_onebody_basis(pair_row, pair_col, row, col, *lookup)

    assert ik.shape == lj.shape == pair_row.shape

    # The indices point at the elements (i, k) and (l, j).
    i, j = row[pair_row], col[pair_row]
    k, l = row[pair_col], col[pair_col]  # noqa: E741
    assert np.array_equal(row[ik], i)
    assert np.array_equal(col[ik], k)
    assert np.array_equal(row[lj], l)
    assert np.array_equal(col[lj], j)

    # Assemble the pair matrix from the sparse data and compare it to
    # the dense reference everywhere, i.e. also outside the pattern.
    pair_matrix = np.zeros(pattern.shape, dtype=complex)
    pair_matrix[pair_row, pair_col] = a_data[ik] * b_data[lj]

    reference = a[row[:, None], row[None, :]] * b[col[None, :], col[:, None]]

    assert np.allclose(pair_matrix, reference)


@pytest.mark.parametrize("mask", SYMMETRIC_MASKS)
def test_pair_basis_to_onebody_basis_ordering_invariance(mask: np.ndarray):
    """Tests that the pair matrix does not depend on the data ordering.

    The same four-index object has to come out of the row-major and the
    arrowhead ordering of the single-particle data.

    """
    rng = np.random.default_rng(2)
    num_sites = mask.shape[0]
    a = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)

    tensors = []
    for ordering in ("row-major", "arrowhead"):
        row, col = _order_elements(mask, ordering)
        lookup = onebody_lookup(row, col, num_sites)
        __, pair_row, pair_col = _pair_pattern(row, col, mask)
        ik, lj = pair_basis_to_onebody_basis(pair_row, pair_col, row, col, *lookup)

        data = a[row, col]
        tensor = np.zeros((num_sites,) * 4, dtype=complex)
        tensor[row[pair_row], col[pair_row], row[pair_col], col[pair_col]] = (
            data[ik] * data[lj]
        )
        tensors.append(tensor)

    # Only pairs (i, j) and (k, l) that are in the pair basis count.
    reference = np.einsum("ik,lj->ijkl", a, a)
    reference *= mask[:, :, None, None] * mask[None, None, :, :]

    assert np.allclose(tensors[0], tensors[1])
    assert np.allclose(tensors[0], reference)


def test_pair_basis_to_onebody_basis_other_ordering():
    """Tests factors that are read from data in a different ordering.

    The pair basis can be ordered differently from the one-body data
    that the factors are read from (as in the exciton solver).

    """
    rng = np.random.default_rng(3)
    mask = _banded_mask(9, 2)
    num_sites = mask.shape[0]
    a = mask * (rng.random(mask.shape) + 0.5)
    b = mask * (rng.random(mask.shape) + 0.5)

    # The one-body data is row-major, the pair basis is arrowhead.
    data_row, data_col = _order_elements(mask, "row-major")
    row, col = _order_elements(mask, "arrowhead")

    indptr, indices, data_positions = onebody_lookup(data_row, data_col, num_sites)
    __, __, pair_positions = onebody_lookup(row, col, num_sites)

    pair_row, pair_col = pair_basis_sparsity(row, col, indptr, indices, pair_positions)
    ik, lj = pair_basis_to_onebody_basis(
        pair_row, pair_col, row, col, indptr, indices, data_positions
    )

    pair_matrix = np.zeros((row.size, row.size))
    pair_matrix[pair_row, pair_col] = (
        a[data_row, data_col][ik] * b[data_row, data_col][lj]
    )
    reference = a[row[:, None], row[None, :]] * b[col[None, :], col[:, None]]

    assert np.allclose(pair_matrix, reference)


def test_pair_basis_to_onebody_basis_not_symmetric():
    """Tests that a missing (l, j) factor is reported.

    For a sparsity pattern that is not structurally symmetric, the
    factor (l, j) of a pair element does not have to exist.

    """
    mask = np.triu(_banded_mask(6, 2))
    row, col = _order_elements(mask, "row-major")
    lookup = onebody_lookup(row, col, mask.shape[0])
    pair_row, pair_col = pair_basis_sparsity(row, col, *lookup)

    with pytest.raises(ValueError):
        pair_basis_to_onebody_basis(pair_row, pair_col, row, col, *lookup)


def _is_block_tridiagonal(pattern: np.ndarray, block_size: int) -> bool:
    """Checks that a dense pattern is block-tridiagonal."""
    row, col = np.nonzero(pattern)
    return bool((np.abs(row // block_size - col // block_size) <= 1).all())


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("offset", [0, 3])
def test_smallest_block_size(mask: np.ndarray, offset: int):
    """Tests the block size against a brute-force search.

    The pair pattern of the mask serves as a matrix with a non-trivial
    band structure. With an offset, the leading rows and columns (the
    arrow tip) are ignored.

    """
    row, col = _order_elements(mask, "arrowhead")
    pattern, pair_row, pair_col = _pair_pattern(row, col, mask)
    size = pattern.shape[0] - offset
    body = pattern[offset:, offset:]

    first, last = row_extents(pair_row, pair_col, size, offset)

    assert first.shape == last.shape == (size,)
    for i in range(size):
        cols = np.nonzero(body[i])[0]
        assert first[i] == (cols.min() if cols.size else i)
        assert last[i] == (cols.max() if cols.size else i)

    block_size = smallest_block_size(first, last)
    reference = next(
        b for b in range(1, max(size, 1) + 1) if _is_block_tridiagonal(body, b)
    )

    assert block_size == reference


def test_smallest_block_size_empty():
    """Tests the block size of an empty matrix."""
    first, last = row_extents(np.zeros(0, dtype=int), np.zeros(0, dtype=int), 0)

    assert smallest_block_size(first, last) == 1
