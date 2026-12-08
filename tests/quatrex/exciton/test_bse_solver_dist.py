# Copyright (c) 2026 ETH Zurich and the authors of the quatrex package.
"""Tests the exciton solver on several ranks against dense references.

The inputs and the references are generated from seeded dense arrays
on every rank, so that they do not depend on the number of ranks. A
rank compares its local section of the results to the references.

"""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sps

from qttools import sparse, xp
from qttools.comm import comm
from qttools.datastructures import DSDBCOO, DSDBSparse
from qttools.utils.gpu_utils import get_device, get_host
from quatrex.coulomb_screening.polarization import hilbert_transform
from quatrex.exciton import ExcitonSolver
from quatrex.exciton.bse_solver import _full_elements, _local_stack_indices

NUM_ELECTRON_ENERGIES = 9
NUM_EXCITON_ENERGIES = 5
ENERGY_STEP = 0.1

pytestmark = pytest.mark.mpi(min_size=2)


@pytest.fixture(autouse=True, scope="module")
def configure_comm():
    """Configures the comm singleton for the DSDBSparse matrices."""
    comm.configure(block_comm_size=1, override=True)


def _banded_mask(num_sites: int, bandwidth: int) -> np.ndarray:
    """Returns a banded, structurally symmetric mask."""
    inds = np.arange(num_sites)
    return np.abs(inds[:, None] - inds[None, :]) <= bandwidth


@pytest.fixture(
    params=[
        pytest.param(_banded_mask(8, 1), id="banded-8-1"),
        pytest.param(_banded_mask(12, 2), id="banded-12-2"),
        pytest.param(_banded_mask(5, 4), id="dense-5"),
    ]
)
def mask(request: pytest.FixtureRequest) -> np.ndarray:
    """The dense mask of the single-particle matrices."""
    return request.param


@pytest.fixture
def block_sizes(mask: np.ndarray) -> np.ndarray:
    """The block sizes of the single-particle matrices."""
    num_sites = mask.shape[0]
    block_size = max(num_sites // 3, 1)
    sizes = [block_size] * (num_sites // block_size)
    sizes[-1] += num_sites - sum(sizes)
    return np.array(sizes)


@pytest.fixture(params=[None, "skew-hermitian"])
def symmetry(request: pytest.FixtureRequest) -> str | None:
    """The storage symmetry of the single-particle matrices."""
    return request.param


def _random_skew_hermitian(mask: np.ndarray, num_energies: int, seed: int):
    """Returns dense random skew-hermitian matrices at all the energies."""
    rng = np.random.default_rng(seed)
    shape = (num_energies, *mask.shape)
    a = mask * (rng.random(shape) + 1j * rng.random(shape) - 0.5)
    return a - a.conj().swapaxes(-1, -2)


def _random_interaction(mask: np.ndarray, seed: int) -> np.ndarray:
    """Returns a dense random real symmetric interaction."""
    rng = np.random.default_rng(seed)
    v = mask * (rng.random(mask.shape) + 0.5)
    return v + v.T


def _distribute(
    dense: np.ndarray, block_sizes: np.ndarray, symmetry: str | None = None
) -> DSDBSparse:
    """Creates a distributed matrix from dense data at all the energies."""
    coo = sparse.coo_matrix(sps.coo_matrix((np.abs(dense).sum(axis=0) != 0) * 1.0j))
    matrix = DSDBCOO.from_sparray(
        coo, block_sizes, (dense.shape[0],), symmetry=symmetry
    )
    rows, cols = get_host(matrix.rows), get_host(matrix.cols)
    local = _local_stack_indices(matrix)
    matrix.data = get_device(dense[local][:, rows, cols])
    return matrix


def _distribute_static(dense: np.ndarray, block_sizes: np.ndarray) -> DSDBSparse:
    """Creates a matrix that is the same on all the ranks."""
    return _distribute(np.repeat(dense[None], comm.stack.size, axis=0), block_sizes)


def _local_dense(matrix: DSDBSparse) -> tuple[np.ndarray, np.ndarray]:
    """Returns the local energies of a matrix and their dense data."""
    if matrix.distribution_state != "stack":
        matrix.dtranspose()
    return _local_stack_indices(matrix), np.asarray(get_host(matrix.to_dense()))


@pytest.fixture
def dense_g(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The dense greater and lesser Green's functions."""
    return (
        _random_skew_hermitian(mask, NUM_ELECTRON_ENERGIES, seed=1),
        _random_skew_hermitian(mask, NUM_ELECTRON_ENERGIES, seed=2),
    )


@pytest.fixture
def solver(
    mask: np.ndarray, block_sizes: np.ndarray, symmetry: str | None
) -> ExcitonSolver:
    """An exciton solver that only knows the single-particle sparsity."""
    g = _distribute(
        np.repeat(mask[None] * 1.0j, comm.stack.size, axis=0), block_sizes, symmetry
    )
    solver = ExcitonSolver.__new__(ExcitonSolver)
    solver.config = SimpleNamespace(
        compute=SimpleNamespace(dsdbsparse_type=DSDBCOO),
        exciton=SimpleNamespace(
            eta=0.0,
            kernel_terms=("exchange", "direct"),
            include_hermitian_part=True,
            copy_boundary_blocks=False,
        ),
    )
    solver.spin_deg = 2
    solver.long_range_coulomb = None
    solver.dtype = xp.complex128
    solver.num_sites = mask.shape[0]
    solver.electron_energies = xp.arange(NUM_ELECTRON_ENERGIES) * ENERGY_STEP
    solver.exciton_energies = xp.arange(NUM_EXCITON_ENERGIES) * ENERGY_STEP
    solver._calc_pair_basis(*_full_elements(g))
    return solver


def _reference_L0(
    solver: ExcitonSolver, dense_greater: np.ndarray, dense_lesser: np.ndarray
) -> dict[str, np.ndarray]:
    """Computes the dense pair propagators at the exciton energies.

    See `test_L0` of the single-rank tests for the formulas.

    """
    num_pairs = solver.size
    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)
    a = dense_greater[:, perm_row[:, None], perm_row[None, :]]
    b = dense_lesser[:, perm_col[None, :], perm_col[:, None]]

    prefactor = -1j / (2 * np.pi) * ENERGY_STEP
    shape = (NUM_ELECTRON_ENERGIES, solver.bta_totalsize, solver.bta_totalsize)
    greater = np.zeros(shape, dtype=complex)
    lesser = np.zeros(shape, dtype=complex)
    for m in range(NUM_ELECTRON_ENERGIES):
        num_terms = NUM_ELECTRON_ENERGIES - m
        greater[m, :num_pairs, :num_pairs] = prefactor * np.sum(
            a[m:] * b[:num_terms], axis=0
        )
        lesser[m, :num_pairs, :num_pairs] = -np.conj(
            prefactor * np.sum(a[:num_terms] * b[m:], axis=0)
        )
    difference = greater - lesser
    energies = xp.arange(NUM_ELECTRON_ENERGIES) * ENERGY_STEP
    retarded = difference / 2 + 1j * ENERGY_STEP / (2 * np.pi) * np.asarray(
        get_host(hilbert_transform(get_device(difference), energies))
    )
    return {
        "greater": greater[:NUM_EXCITON_ENERGIES],
        "lesser": lesser[:NUM_EXCITON_ENERGIES],
        "r": retarded[:NUM_EXCITON_ENERGIES],
    }


def test_L0(
    solver: ExcitonSolver,
    block_sizes: np.ndarray,
    symmetry: str | None,
    dense_g: tuple[np.ndarray, np.ndarray],
):
    """Tests the distributed pair propagator against a dense reference."""
    g_greater = _distribute(dense_g[0], block_sizes, symmetry)
    g_lesser = _distribute(dense_g[1], block_sizes, symmetry)
    reference = _reference_L0(solver, *dense_g)

    solver._alloc_L0_bta()
    solver._calc_L0_less_fft_bta(g_greater, g_lesser, solver.electron_energies)

    for name in ("greater", "lesser", "r"):
        local, dense = _local_dense(getattr(solver, f"L0_{name}_bta"))
        assert np.abs(reference[name]).max() > 0
        assert np.allclose(dense, reference[name][local])


def test_solve(
    solver: ExcitonSolver,
    mask: np.ndarray,
    block_sizes: np.ndarray,
    symmetry: str | None,
    dense_g: tuple[np.ndarray, np.ndarray],
):
    """Tests the distributed screened interaction with the full kernel.

    The reference is the dense solve in the pair basis, see
    `test_full_kernel` of the single-rank tests.

    """
    pytest.importorskip("serinv")
    if solver.arrow_num_blocks < 1:
        pytest.skip("The BTA solve needs off-diagonal pairs.")
    num_sites = mask.shape[0]
    v = _random_interaction(mask, seed=10)
    w = _random_interaction(mask, seed=11)
    solver.coulomb_matrix = _distribute_static(v, block_sizes)
    static = _distribute_static(w, block_sizes)

    g_greater = _distribute(dense_g[0], block_sizes, symmetry)
    g_lesser = _distribute(dense_g[1], block_sizes, symmetry)
    # NOTE: The outputs have more energies than the exciton solver,
    # and their data is overwritten.
    garbage = _random_skew_hermitian(mask, NUM_ELECTRON_ENERGIES, seed=12)
    outputs = {
        "lesser": _distribute(garbage, block_sizes),
        "greater": _distribute(garbage, block_sizes),
    }
    solver.solve(
        g_greater, g_lesser, static, out=(outputs["lesser"], outputs["greater"])
    )

    L0 = _reference_L0(solver, *dense_g)
    kernel = np.zeros((solver.bta_totalsize,) * 2, dtype=complex)
    kernel[: solver.size, : solver.size] = get_host(solver.kernel_bta.toarray())
    reorder = get_host(solver.permuted_sparsity.row)[:num_sites]

    for name, matrix in outputs.items():
        local, result = _local_dense(matrix)
        for ie, energy in enumerate(local):
            if energy >= NUM_EXCITON_ENERGIES:
                # The energies that are not computed are zero.
                assert not result[ie].any()
                continue
            x = np.linalg.inv(np.eye(solver.bta_totalsize) - L0["r"][energy] @ kernel)
            pair = x @ L0[name][energy] @ x.conj().T
            p2 = np.zeros((num_sites, num_sites), dtype=complex)
            p2[np.ix_(reorder, reorder)] = pair[:num_sites, :num_sites]
            reference = 1j * (solver.spin_deg * v @ p2 @ v.conj().T).imag
            reference = mask * (reference - reference.conj().T) / 2
            assert np.abs(reference).max() > 0
            assert np.allclose(result[ie], reference)

    # NOTE: All the ranks have the response at all the energies.
    # The retarded response and the polarizability of the device.
    rng = np.random.default_rng(13)
    positions = rng.random((num_sites, 3)) * 10.0
    response = np.asarray(get_host(solver.gather_response()))
    polarizability = np.asarray(
        get_host(solver.compute_polarizability(get_device(positions)))
    )
    assert response.shape == (NUM_EXCITON_ENERGIES, num_sites, num_sites)
    assert polarizability.shape == (NUM_EXCITON_ENERGIES, 3, 3)
    centered = positions - positions.mean(axis=0)
    for ie in range(NUM_EXCITON_ENERGIES):
        x = np.linalg.inv(np.eye(solver.bta_totalsize) - L0["r"][ie] @ kernel)
        pair = x @ L0["r"][ie]
        p2 = np.zeros((num_sites, num_sites), dtype=complex)
        p2[np.ix_(reorder, reorder)] = pair[:num_sites, :num_sites]
        assert np.abs(p2).max() > 0
        assert np.allclose(response[ie], p2)
        reference = -14.399645 * solver.spin_deg * centered.T @ p2 @ centered
        assert np.allclose(polarizability[ie], reference)


def test_static_screening(
    solver: ExcitonSolver,
    mask: np.ndarray,
    block_sizes: np.ndarray,
    symmetry: str | None,
):
    """Tests the distributed static screening against a dense reference."""
    num_energies = NUM_ELECTRON_ENERGIES
    energies = np.arange(num_energies) * ENERGY_STEP + 1e-6
    dense_lesser = _random_skew_hermitian(mask, num_energies, seed=5)
    dense_greater = _random_skew_hermitian(mask, num_energies, seed=6)
    v = _random_interaction(mask, seed=7)

    w_lesser = _distribute(dense_lesser, block_sizes, symmetry)
    w_greater = _distribute(dense_greater, block_sizes, symmetry)
    solver.coulomb_matrix = _distribute_static(v, block_sizes)

    static = solver.compute_static_screening(w_lesser, w_greater, xp.asarray(energies))

    reference = v.astype(complex)
    for m in range(1, num_energies):
        positive = dense_greater[m] - dense_lesser[m]
        negative = dense_lesser[m].T - dense_greater[m].T
        reference += (
            -1j / (2 * np.pi) * ENERGY_STEP * (positive - negative) / energies[m]
        )

    __, result = _local_dense(static)
    # All the ranks have the same statically screened interaction.
    assert result.shape[0] == 1
    assert np.allclose(result[0], reference)
