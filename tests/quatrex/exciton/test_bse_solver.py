# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.
"""Tests the pair basis of the exciton solver against dense references.

The pair basis is the set of non-zero elements $(i, j)$ of the
single-particle matrices. In the arrowhead ordering, the diagonal pairs
$(i, i)$ come first (the "tip"), followed by the off-diagonal pairs, so
that the pair matrix

$$
L^0_{(ij),(kl)} = G_{ik} \\, G_{lj}
$$

is block-tridiagonal with an arrowhead (BTA).

"""

import numpy as np
import pytest
import scipy.sparse as sps

from qttools import sparse
from qttools.utils.gpu_utils import get_host
from quatrex.exciton import ExcitonSolver


def _banded_mask(num_sites: int, bandwidth: int) -> np.ndarray:
    """Returns a banded, structurally symmetric mask."""
    inds = np.arange(num_sites)
    return np.abs(inds[:, None] - inds[None, :]) <= bandwidth


def _box_mask(num_layers: int, layer_size: int, num_neighbors: int) -> np.ndarray:
    """Returns the mask of a layered device.

    All sites of a layer couple to all sites of the layers up to
    `num_neighbors` away, like the "box" interaction cutoff along the
    transport direction that quatrex uses.

    """
    layer = np.repeat(np.arange(num_layers), layer_size)
    return np.abs(layer[:, None] - layer[None, :]) <= num_neighbors


MASKS = [
    pytest.param(_banded_mask(8, 1), id="banded-8-1"),
    pytest.param(_banded_mask(12, 2), id="banded-12-2"),
    pytest.param(_banded_mask(10, 4), id="banded-10-4"),
    pytest.param(_banded_mask(5, 4), id="dense-5"),
    pytest.param(np.eye(6, dtype=bool), id="diagonal-6"),
    pytest.param(_box_mask(6, 2, 0), id="box-6x2-0"),
    pytest.param(_box_mask(6, 2, 1), id="box-6x2-1"),
    pytest.param(_box_mask(5, 3, 1), id="box-5x3-1"),
    pytest.param(_box_mask(8, 2, 2), id="box-8x2-2"),
]


@pytest.fixture(params=MASKS)
def mask(request: pytest.FixtureRequest) -> np.ndarray:
    """The dense mask of the single-particle matrices."""
    return request.param


@pytest.fixture
def solver(mask: np.ndarray) -> ExcitonSolver:
    """An exciton solver that only knows the single-particle sparsity.

    The pair basis only depends on the sparsity pattern, so the solver
    is not initialized from a config and a device.

    """
    solver = ExcitonSolver.__new__(ExcitonSolver)
    solver.ordering = "arrowhead"
    solver.num_sites = mask.shape[0]
    solver.sparsity = sparse.coo_matrix(sps.coo_matrix(mask.astype(np.complex128)))
    solver._calc_pair_basis()
    return solver


def _dense_pair_matrix(
    a: np.ndarray, b: np.ndarray, row: np.ndarray, col: np.ndarray
) -> np.ndarray:
    """Dense reference $L^0_{(ij),(kl)} = A_{ik} B_{lj}$ in a pair basis."""
    return a[row[:, None], row[None, :]] * b[col[None, :], col[:, None]]


def _random_matrices(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two dense single-particle matrices with the sparsity of the mask."""
    rng = np.random.default_rng(0)
    a = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)
    b = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)
    return a, b


def test_sizes(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the sizes of the pair basis."""
    num_sites = mask.shape[0]
    num_pairs = int(mask.sum())
    row, col = np.nonzero(mask)
    pair_nnz = int((mask[row[:, None], row[None, :]] & mask[col[:, None], col]).sum())

    assert solver.size == num_pairs
    assert solver.nnz == pair_nnz
    assert solver.tipsize == num_sites

    assert solver.pair_sparsity.shape == (num_pairs, num_pairs)
    assert solver.pair_sparsity.nnz == pair_nnz
    assert solver.pair_sparsity_bta.shape == (num_pairs, num_pairs)
    assert solver.pair_sparsity_bta.nnz == pair_nnz

    # The padded sizes can hold the whole pair basis.
    assert solver.totalsize == solver.num_blocks * solver.blocksize
    assert solver.totalsize >= num_pairs
    assert solver.arrowsize == solver.arrow_num_blocks * solver.arrow_blocksize
    assert solver.arrowsize >= num_pairs - num_sites
    assert solver.bta_totalsize == solver.tipsize + solver.arrowsize


def test_arrowhead_permutation(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the arrowhead ordering of the pair basis."""
    num_sites = mask.shape[0]
    row = get_host(solver.sparsity.row)
    col = get_host(solver.sparsity.col)
    perm = get_host(solver.permutation)
    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)

    # It is a permutation of the single-particle elements.
    assert np.array_equal(np.sort(perm), np.arange(row.size))
    assert np.array_equal(perm_row, row[perm])
    assert np.array_equal(perm_col, col[perm])

    # The tip holds the diagonal pairs (i, i), ordered by site.
    assert np.array_equal(perm_row[:num_sites], np.arange(num_sites))
    assert np.array_equal(perm_col[:num_sites], np.arange(num_sites))

    # The rest are the off-diagonal pairs, ordered by their first site.
    assert (perm_row[num_sites:] != perm_col[num_sites:]).all()
    assert (np.diff(perm_row[num_sites:]) >= 0).all()


def test_inverse_tables(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the lookup tables from matrix indices to data positions."""
    row = get_host(solver.sparsity.row)
    col = get_host(solver.sparsity.col)
    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)
    inverse_table = get_host(solver.inverse_table)
    inverse_table_bta = get_host(solver.inverse_table_bta)

    assert inverse_table.shape == inverse_table_bta.shape == mask.shape
    assert np.array_equal(inverse_table[row, col], np.arange(row.size))
    assert np.array_equal(inverse_table_bta[perm_row, perm_col], np.arange(row.size))

    # The two tables are related by the permutation.
    perm = get_host(solver.permutation)
    assert np.array_equal(inverse_table[perm_row, perm_col], perm)


def test_pair_sparsity(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the pair sparsity patterns against dense references."""
    for pattern, sparsity in (
        (solver.pair_sparsity, solver.sparsity),
        (solver.pair_sparsity_bta, solver.permuted_sparsity),
    ):
        row = get_host(sparsity.row)
        col = get_host(sparsity.col)
        reference = mask[row[:, None], row[None, :]] & mask[col[:, None], col]
        dense = np.zeros(pattern.shape, dtype=bool)
        dense[get_host(pattern.row), get_host(pattern.col)] = True

        assert np.array_equal(dense, reference)


def test_pair_matrix(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the assembly of a pair matrix in the original ordering."""
    a, b = _random_matrices(mask)
    row = get_host(solver.sparsity.row)
    col = get_host(solver.sparsity.col)
    pair_row = get_host(solver.pair_sparsity.row)
    pair_col = get_host(solver.pair_sparsity.col)

    pair_matrix = np.zeros(solver.pair_sparsity.shape, dtype=complex)
    pair_matrix[pair_row, pair_col] = a[row, col][solver.ik] * b[row, col][solver.Lj]

    assert np.allclose(pair_matrix, _dense_pair_matrix(a, b, row, col))


def test_pair_matrix_bta(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the assembly of a pair matrix in the arrowhead ordering.

    The pair matrix is in the arrowhead ordering, but its two factors
    are read from the single-particle data in the original ordering.

    """
    a, b = _random_matrices(mask)
    row = get_host(solver.sparsity.row)
    col = get_host(solver.sparsity.col)
    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)
    pair_row = get_host(solver.pair_sparsity_bta.row)
    pair_col = get_host(solver.pair_sparsity_bta.col)

    pair_matrix = np.zeros(solver.pair_sparsity_bta.shape, dtype=complex)
    pair_matrix[pair_row, pair_col] = (
        a[row, col][solver.ik_bta] * b[row, col][solver.Lj_bta]
    )

    assert np.allclose(pair_matrix, _dense_pair_matrix(a, b, perm_row, perm_col))


def test_block_tridiagonal_structure(solver: ExcitonSolver):
    """Tests that the pair matrix fits into the block-tridiagonal blocks."""
    block_row = get_host(solver.pair_sparsity.row) // solver.blocksize
    block_col = get_host(solver.pair_sparsity.col) // solver.blocksize

    assert (np.abs(block_row - block_col) <= 1).all()


def test_bta_structure(solver: ExcitonSolver):
    """Tests that the pair matrix fits into the BTA blocks.

    Outside the tip rows and columns, every non-zero element has to be
    in a diagonal or a first off-diagonal block. Anything else is
    silently dropped when the system matrix is assembled.

    """
    pair_row = get_host(solver.pair_sparsity_bta.row)
    pair_col = get_host(solver.pair_sparsity_bta.col)

    in_arrow = (pair_row >= solver.tipsize) & (pair_col >= solver.tipsize)
    block_row = (pair_row[in_arrow] - solver.tipsize) // solver.arrow_blocksize
    block_col = (pair_col[in_arrow] - solver.tipsize) // solver.arrow_blocksize

    assert (np.abs(block_row - block_col) <= 1).all()
