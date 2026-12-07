# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.
"""Tests the pair-interaction index helpers against dense references.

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
    pair_basis_sparsity,
    pair_basis_to_onebody_basis,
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


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("ordering", ORDERINGS)
def test_pair_basis_sparsity(mask: np.ndarray, ordering: str):
    """Tests the pair sparsity pattern against a dense reference."""
    row, col = _order_elements(mask, ordering)

    pattern = pair_basis_sparsity(row, col, mask)

    assert pattern.dtype == np.bool_
    assert pattern.shape == (row.size, row.size)
    assert np.array_equal(pattern, _dense_pair_sparsity_pattern(row, col, mask))


@pytest.mark.parametrize("mask", SYMMETRIC_MASKS)
@pytest.mark.parametrize("ordering", ORDERINGS)
def test_pair_basis_sparsity_symmetric(mask: np.ndarray, ordering: str):
    """Tests that a symmetric mask gives a symmetric pair pattern."""
    row, col = _order_elements(mask, ordering)

    pattern = pair_basis_sparsity(row, col, mask)

    assert np.array_equal(pattern, pattern.T)
    # Every pair interacts with itself, since the diagonal is full.
    assert pattern.diagonal().all()


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_pair_basis_sparsity_first_element(ordering: str):
    """Tests that the element stored at position 0 is not dropped.

    A lookup table of data positions can not be used as the mask: the
    first element sits at position 0, which is indistinguishable from
    the zeros that mark the missing elements.

    """
    mask = _banded_mask(6, 1)
    row, col = _order_elements(mask, ordering)

    positions = np.zeros(mask.shape, dtype=np.uint32)
    positions[row, col] = np.arange(row.size)

    pattern = pair_basis_sparsity(row, col, mask)
    wrong_pattern = pair_basis_sparsity(row, col, positions != 0)

    # The pair elements that need the single-particle element stored at
    # position 0, either as the first or as the second factor.
    first = (row[0], col[0])
    needs_first = ((row[:, None] == first[0]) & (row[None, :] == first[1])) | (
        (col[:, None] == first[0]) & (col[None, :] == first[1])
    )

    assert np.array_equal(pattern, _dense_pair_sparsity_pattern(row, col, mask))
    assert (pattern & needs_first).any()
    # Using the positions as the mask loses exactly these elements.
    assert not (wrong_pattern & needs_first).any()
    assert np.array_equal(wrong_pattern, pattern & ~needs_first)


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

    # Lookup table from matrix indices to the position in the data.
    positions = np.zeros((num_sites, num_sites), dtype=np.uint32)
    positions[row, col] = np.arange(row.size)

    pattern = pair_basis_sparsity(row, col, mask)
    pair_row, pair_col = np.nonzero(pattern)

    ik, lj = pair_basis_to_onebody_basis(pair_row, pair_col, row, col, positions)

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
        positions = np.zeros((num_sites, num_sites), dtype=np.uint32)
        positions[row, col] = np.arange(row.size)

        pattern = pair_basis_sparsity(row, col, mask)
        pair_row, pair_col = np.nonzero(pattern)
        ik, lj = pair_basis_to_onebody_basis(pair_row, pair_col, row, col, positions)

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
