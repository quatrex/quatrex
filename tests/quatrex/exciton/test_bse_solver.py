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

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sps
from mpi4py.MPI import COMM_WORLD as global_comm

from qttools import sparse, xp
from qttools.comm import comm
from qttools.datastructures import DSDBCOO, DSDBSparse
from qttools.utils.gpu_utils import get_device, get_host
from quatrex.exciton import ExcitonSolver
from quatrex.exciton.bse_solver import _copy_boundary_blocks, _full_data, _full_elements

NUM_ELECTRON_ENERGIES = 7
NUM_EXCITON_ENERGIES = 3
ENERGY_STEP = 0.1

# NOTE: The dense references assume that one rank holds the whole energy
# stack. The distributed solver is tested in `test_bse_solver_dist.py`.
pytestmark = pytest.mark.skipif(
    global_comm.size > 1, reason="Serial test, see test_bse_solver_dist.py."
)


@pytest.fixture(autouse=True, scope="module")
def configure_comm():
    """Configures the comm singleton for the DSDBSparse matrices."""
    comm.configure(block_comm_size=1, override=True)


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


@pytest.fixture(params=["single-block", "blocks"])
def block_sizes(request: pytest.FixtureRequest, mask: np.ndarray) -> np.ndarray:
    """The block sizes of the single-particle matrices.

    With more than one block, the data of a DSDBSparse matrix is not in
    the row-major ordering of the sparsity pattern.

    """
    num_sites = mask.shape[0]
    if request.param == "single-block":
        return np.array([num_sites])
    block_size = max(num_sites // 3, 1)
    sizes = [block_size] * (num_sites // block_size)
    sizes[-1] += num_sites - sum(sizes)
    return np.array(sizes)


@pytest.fixture(params=[None, "skew-hermitian"])
def symmetry(request: pytest.FixtureRequest) -> str | None:
    """The symmetry of the Green's functions.

    With a symmetry, only the upper triangle of the matrices is stored.

    """
    return request.param


def _create_g(
    mask: np.ndarray, block_sizes: np.ndarray, symmetry: str | None, seed: int
) -> DSDBSparse:
    """Creates a single-particle matrix with random data."""
    rng = np.random.default_rng(seed)
    coo = sparse.coo_matrix(sps.coo_matrix(mask.astype(np.complex128)))
    g = DSDBCOO.from_sparray(
        coo, block_sizes, (NUM_ELECTRON_ENERGIES,), symmetry=symmetry
    )
    shape = g.data.shape
    data = rng.random(shape) + 1j * rng.random(shape) - 0.5
    if symmetry == "skew-hermitian":
        # The diagonal of a skew-hermitian matrix is imaginary.
        diagonal = get_host(g.rows == g.cols)
        data[..., diagonal] = 1j * data[..., diagonal].imag
    g.data[:] = get_device(data)
    return g


@pytest.fixture
def g_greater(
    mask: np.ndarray, block_sizes: np.ndarray, symmetry: str | None
) -> DSDBSparse:
    """A random greater Green's function."""
    return _create_g(mask, block_sizes, symmetry, seed=1)


@pytest.fixture
def g_lesser(
    mask: np.ndarray, block_sizes: np.ndarray, symmetry: str | None
) -> DSDBSparse:
    """A random lesser Green's function."""
    return _create_g(mask, block_sizes, symmetry, seed=2)


@pytest.fixture
def onebody_elements(g_greater: DSDBSparse) -> tuple[np.ndarray, np.ndarray]:
    """All the non-zero elements of the Green's functions."""
    return _full_elements(g_greater)


@pytest.fixture
def solver(
    mask: np.ndarray, onebody_elements: tuple[np.ndarray, np.ndarray]
) -> ExcitonSolver:
    """An exciton solver that only knows the single-particle sparsity.

    The pair basis only depends on the sparsity pattern and the ordering
    of the single-particle data, so the solver is not initialized from
    a config and a device.

    """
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
    solver._calc_pair_basis(*onebody_elements)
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

    assert solver.pair_sparsity_bta.shape == (num_pairs, num_pairs)
    assert solver.pair_sparsity_bta.nnz == pair_nnz

    # The padded sizes can hold the whole pair basis.
    assert solver.arrowsize == solver.arrow_num_blocks * solver.arrow_blocksize
    assert solver.arrowsize >= num_pairs - num_sites
    assert solver.bta_totalsize == solver.tipsize + solver.arrowsize


def test_full_elements(mask: np.ndarray, g_greater: DSDBSparse):
    """Tests that all the elements are recovered from symmetric storage."""
    row, col = _full_elements(g_greater)
    data = get_host(_full_data(g_greater))
    dense = np.asarray(get_host(g_greater.to_dense()))

    assert row.size == mask.sum()
    assert data.shape == (NUM_ELECTRON_ENERGIES, row.size)
    found = np.zeros_like(mask)
    found[row, col] = True
    assert np.array_equal(found, mask)
    assert np.allclose(data, dense[:, row, col])


def test_arrowhead_permutation(
    solver: ExcitonSolver,
    mask: np.ndarray,
    onebody_elements: tuple[np.ndarray, np.ndarray],
):
    """Tests the arrowhead ordering of the pair basis."""
    num_sites = mask.shape[0]
    row, col = onebody_elements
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

    # The rest are the off-diagonal pairs, ordered by row and column.
    # This does not depend on the ordering of the single-particle data.
    off_row, off_col = np.nonzero(mask & ~np.eye(num_sites, dtype=bool))
    assert np.array_equal(perm_row[num_sites:], off_row)
    assert np.array_equal(perm_col[num_sites:], off_col)


def test_pair_index(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the lookup from matrix indices to pair-basis positions."""
    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)
    num_pairs = perm_row.size

    assert np.array_equal(solver._pair_index(perm_row, perm_col), np.arange(num_pairs))
    # The diagonal pairs make up the tip.
    sites = np.arange(mask.shape[0])
    assert np.array_equal(solver._pair_index(sites, sites), sites)

    # Pairs outside of the basis are reported.
    missing_row, missing_col = np.nonzero(~mask)
    if missing_row.size:
        with pytest.raises(ValueError):
            solver._pair_index(missing_row, missing_col)


def test_pair_sparsity(solver: ExcitonSolver, mask: np.ndarray):
    """Tests the pair sparsity pattern against a dense reference."""
    pattern = solver.pair_sparsity_bta
    row = get_host(solver.permuted_sparsity.row)
    col = get_host(solver.permuted_sparsity.col)
    reference = mask[row[:, None], row[None, :]] & mask[col[:, None], col]
    dense = np.zeros(pattern.shape, dtype=bool)
    dense[get_host(pattern.row), get_host(pattern.col)] = True

    assert np.array_equal(dense, reference)


def test_pair_matrix_bta(
    solver: ExcitonSolver,
    mask: np.ndarray,
    onebody_elements: tuple[np.ndarray, np.ndarray],
):
    """Tests the assembly of a pair matrix in the BTA layout.

    The index arrays follow the ordering of the data of the pair
    matrices, and the two factors are read from the single-particle
    data in its own ordering.

    """
    a, b = _random_matrices(mask)
    row, col = onebody_elements
    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)
    pair_row = get_host(solver._L0_template.rows)
    pair_col = get_host(solver._L0_template.cols)
    num_pairs = solver.size

    assert pair_row.size == solver.nnz

    pair_matrix = np.zeros((solver.bta_totalsize,) * 2, dtype=complex)
    pair_matrix[pair_row, pair_col] = (
        a[row, col][solver.ik_bta] * b[row, col][solver.Lj_bta]
    )

    reference = np.zeros_like(pair_matrix)
    reference[:num_pairs, :num_pairs] = _dense_pair_matrix(a, b, perm_row, perm_col)

    assert np.allclose(pair_matrix, reference)


@pytest.mark.parametrize("eta", [0.0, 1e-12, 0.07])
@pytest.mark.parametrize("include_hermitian_part", [True, False])
def test_L0(
    solver: ExcitonSolver,
    mask: np.ndarray,
    g_greater: DSDBSparse,
    g_lesser: DSDBSparse,
    eta: float,
    include_hermitian_part: bool,
):
    """Tests the non-interacting pair propagator against a dense reference.

    In the pair basis, with the energy spacing $\\Delta$, the pair
    propagator of one spin is

    $$
    L^{0,>}_{(ij),(kl)}(\\omega_m) = -\\frac{i \\Delta}{2 \\pi}
        \\sum_n G^>_{ik}(E_{n+m}) \\, G^<_{lj}(E_n), \\qquad
    L^{0,<}_{(ij),(kl)}(\\omega_m) = -\\left[ -\\frac{i \\Delta}{2 \\pi}
        \\sum_n G^>_{ik}(E_n) \\, G^<_{lj}(E_{n+m}) \\right]^*,
    $$

    and the retarded part is the sum of a skew-hermitian and a
    hermitian part,

    $$
    L^{0,R}(\\omega_m) = \\frac{1}{2} D(\\omega_m)
        + \\frac{i \\Delta}{2 \\pi} \\sum_{n \\neq m}
        \\frac{D(\\omega_n)}{\\omega_m - \\omega_n}, \\qquad
    D = L^{0,>} - L^{0,<},
    $$

    where the sum runs over the positive and the negative energies of
    the whole electron energy window, with $D(-\\omega) = D(\\omega)^*$.
    This is the Hilbert transform of the polarization, which truncates
    the energy differences to the energy window.

    With a broadening $\\eta$, the retarded part is convolved with a
    Lorentzian that is normalized on the energy grid. Without the
    hermitian part, the retarded part is $D / 2$.

    """
    num_pairs = solver.size
    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)

    # Dense factors in the pair basis: A[n] = G>_ik and B[n] = G<_lj.
    dense_greater = np.asarray(get_host(g_greater.to_dense()))
    dense_lesser = np.asarray(get_host(g_lesser.to_dense()))
    a = dense_greater[:, perm_row[:, None], perm_row[None, :]]
    b = dense_lesser[:, perm_col[None, :], perm_col[:, None]]

    prefactor = -1j / (2 * np.pi) * ENERGY_STEP
    # NOTE: The principal value integral of the retarded part needs all
    # the energies, the solver only keeps the exciton ones.
    shape = (NUM_ELECTRON_ENERGIES, solver.bta_totalsize, solver.bta_totalsize)
    ref_greater = np.zeros(shape, dtype=complex)
    ref_lesser = np.zeros(shape, dtype=complex)
    for m in range(NUM_ELECTRON_ENERGIES):
        num_terms = NUM_ELECTRON_ENERGIES - m
        ref_greater[m, :num_pairs, :num_pairs] = prefactor * np.sum(
            a[m:] * b[:num_terms], axis=0
        )
        ref_lesser[m, :num_pairs, :num_pairs] = -np.conj(
            prefactor * np.sum(a[:num_terms] * b[m:], axis=0)
        )
    difference = ref_greater - ref_lesser
    ref_retarded = difference / 2
    for m in range(NUM_ELECTRON_ENERGIES if include_hermitian_part else 0):
        principal_value = np.zeros(shape[1:], dtype=complex)
        for n in range(NUM_ELECTRON_ENERGIES):
            if n != m:
                principal_value += difference[n] / ((m - n) * ENERGY_STEP)
            # The negative energies, as far as the energy difference
            # is inside of the energy window.
            if 0 < m + n < NUM_ELECTRON_ENERGIES:
                principal_value += difference[n].conj() / ((m + n) * ENERGY_STEP)
        ref_retarded[m] += 1j * ENERGY_STEP / (2 * np.pi) * principal_value
    if eta > 0:
        # The Lorentzian on the grid that is symmetric around zero. The
        # negative energies are R(-w) = R(w)^*, L0^>(-w) = -L0^<(w)^*
        # and L0^<(-w) = -L0^>(w)^*.
        unbroadened = (ref_retarded.copy(), ref_greater.copy(), ref_lesser.copy())
        mirrored = (
            ref_retarded.conj(),
            -ref_lesser.conj(),
            -ref_greater.conj(),
        )
        for m in range(NUM_ELECTRON_ENERGIES):
            norm = 0.0
            for ref in (ref_retarded, ref_greater, ref_lesser):
                ref[m] = 0.0
            for n in range(-(NUM_ELECTRON_ENERGIES - 1), NUM_ELECTRON_ENERGIES):
                weight = eta / (((m - n) * ENERGY_STEP) ** 2 + eta**2)
                norm += weight
                for ref, positive, negative in zip(
                    (ref_retarded, ref_greater, ref_lesser), unbroadened, mirrored
                ):
                    ref[m] += weight * (positive[n] if n >= 0 else negative[-n])
            for ref in (ref_retarded, ref_greater, ref_lesser):
                ref[m] /= norm
    ref_greater = ref_greater[:NUM_EXCITON_ENERGIES]
    ref_lesser = ref_lesser[:NUM_EXCITON_ENERGIES]
    ref_retarded = ref_retarded[:NUM_EXCITON_ENERGIES]

    solver.config.exciton.eta = eta
    solver.config.exciton.include_hermitian_part = include_hermitian_part

    solver._alloc_L0_bta()
    solver._calc_L0_less_fft_bta(g_greater, g_lesser, solver.electron_energies)

    assert np.allclose(get_host(solver.L0_greater_bta.to_dense()), ref_greater)
    assert np.allclose(get_host(solver.L0_lesser_bta.to_dense()), ref_lesser)
    assert np.allclose(get_host(solver.L0_r_bta.to_dense()), ref_retarded)


def _create_matrix(
    dense: np.ndarray, block_sizes: np.ndarray, symmetry: str | None
) -> DSDBSparse:
    """Creates a matrix without a stack dimension from a dense array."""
    coo = sparse.coo_matrix(sps.coo_matrix(dense))
    return DSDBCOO.from_sparray(coo, block_sizes, (1,), symmetry=symmetry)


@pytest.mark.parametrize(
    "kernel_terms",
    [("exchange", "direct"), ("exchange",), ("direct",), ()],
)
@pytest.mark.parametrize("long_range", [False, True])
@pytest.mark.parametrize("kernel_symmetry", [None, "hermitian"])
def test_kernel(
    solver: ExcitonSolver,
    mask: np.ndarray,
    block_sizes: np.ndarray,
    kernel_symmetry: str | None,
    long_range: bool,
    kernel_terms: tuple[str, ...],
):
    """Tests the kernel against a dense reference.

    The bare interaction (exchange) couples the diagonal pairs, and the
    screened interaction (direct) is on the diagonal of the pair matrix:

    $$
    K_{(ij),(kl)} = 2 \\, V_{ik} \\, \\delta_{ij} \\delta_{kl}
        - W_{ij} \\, \\delta_{ik} \\delta_{jl}
    $$

    """
    solver.config.exciton.kernel_terms = kernel_terms
    rng = np.random.default_rng(4)
    num_sites = mask.shape[0]
    v = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)
    w = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)
    if kernel_symmetry == "hermitian":
        v = v + v.conj().T
        w = w + w.conj().T

    solver.coulomb_matrix = _create_matrix(v, block_sizes, kernel_symmetry)
    if long_range:
        # The bare interaction between all the sites, not only the ones
        # of the sparsity pattern.
        v = rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5
        solver.long_range_coulomb = get_device(v)
    solver._calc_kernel_bta(_create_matrix(w, block_sizes, kernel_symmetry))

    perm_row = get_host(solver.permuted_sparsity.row)
    perm_col = get_host(solver.permuted_sparsity.col)
    reference = np.zeros((solver.size, solver.size), dtype=complex)
    if "exchange" in kernel_terms:
        reference[:num_sites, :num_sites] = solver.spin_deg * v
    if "direct" in kernel_terms:
        reference[np.diag_indices(solver.size)] -= w[perm_row, perm_col]

    assert np.allclose(get_host(solver.kernel_bta.toarray()), reference)


@pytest.mark.parametrize("storage_symmetry", [None, "skew-hermitian"])
def test_static_screening(
    solver: ExcitonSolver,
    mask: np.ndarray,
    block_sizes: np.ndarray,
    storage_symmetry: str | None,
):
    """Tests the statically screened interaction against a dense reference.

    The reference integrates over the positive and the negative
    energies, with $W^<(-\\omega) = W^>(\\omega)^T$ and
    $W^>(-\\omega) = W^<(\\omega)^T$.

    """
    rng = np.random.default_rng(5)
    num_energies = NUM_ELECTRON_ENERGIES
    energies = np.arange(num_energies) * ENERGY_STEP + 1e-6

    def _random_skew_hermitian() -> np.ndarray:
        shape = (num_energies, *mask.shape)
        a = mask * (rng.random(shape) + 1j * rng.random(shape) - 0.5)
        return a - a.conj().swapaxes(-1, -2)

    dense_lesser = _random_skew_hermitian()
    dense_greater = _random_skew_hermitian()
    v = mask * (rng.random(mask.shape) + 1j * rng.random(mask.shape) + 0.5)
    v = v + v.conj().T

    coo = sparse.coo_matrix(sps.coo_matrix(mask.astype(np.complex128)))
    w_lesser = DSDBCOO.from_sparray(
        coo, block_sizes, (num_energies,), symmetry=storage_symmetry
    )
    w_greater = DSDBCOO.from_sparray(
        coo, block_sizes, (num_energies,), symmetry=storage_symmetry
    )
    rows, cols = get_host(w_lesser.rows), get_host(w_lesser.cols)
    w_lesser.data[:] = get_device(dense_lesser[:, rows, cols])
    w_greater.data[:] = get_device(dense_greater[:, rows, cols])
    solver.coulomb_matrix = _create_matrix(
        v, block_sizes, None if storage_symmetry is None else "hermitian"
    )

    static = solver.compute_static_screening(w_lesser, w_greater, xp.asarray(energies))

    reference = v.astype(complex)
    for m in range(1, num_energies):
        positive = dense_greater[m] - dense_lesser[m]
        negative = dense_lesser[m].T - dense_greater[m].T
        reference += (
            -1j
            / (2 * np.pi)
            * ENERGY_STEP
            * (positive / energies[m] + negative / (-energies[m]))
        )

    result = np.asarray(get_host(static.to_dense())).reshape(mask.shape)
    assert np.allclose(result, reference)
    # The statically screened interaction is hermitian.
    assert np.allclose(result, result.conj().T)


def test_w_is_skew_hermitian(
    solver: ExcitonSolver,
    mask: np.ndarray,
    block_sizes: np.ndarray,
    symmetry: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    """Tests that the screened interaction of the solver is skew-hermitian."""
    rng = np.random.default_rng(6)
    num_sites = mask.shape[0]
    shape = (num_sites, num_sites, NUM_EXCITON_ENERGIES)
    p2 = [rng.random(shape) + 1j * rng.random(shape) for __ in range(3)]

    monkeypatch.setattr(solver, "_calc_L0_less_fft_bta", lambda *args: None)
    monkeypatch.setattr(
        solver, "_solve_L_interacting_BTA", lambda: tuple(map(get_device, p2))
    )

    g = _create_g(mask, block_sizes, symmetry, seed=1)
    v = mask * (rng.random(mask.shape) + 0.5)
    solver.coulomb_matrix = _create_matrix(v, block_sizes, None)
    # NOTE: A different screened interaction, so that the kernel does
    # not cancel on the diagonal pairs.
    static = _create_matrix(2 * v, block_sizes, None)
    w_lesser = _create_g(mask, block_sizes, None, seed=7)
    w_greater = _create_g(mask, block_sizes, None, seed=8)

    solver.solve(g, g, static, out=(w_lesser, w_greater))

    for w in (w_lesser, w_greater):
        dense = np.asarray(get_host(w.to_dense()))
        assert np.abs(dense[:NUM_EXCITON_ENERGIES]).max() > 0
        assert np.allclose(dense, -dense.conj().swapaxes(-1, -2))
        # The energies that are not computed are zero.
        assert not dense[NUM_EXCITON_ENERGIES:].any()


@pytest.mark.parametrize("long_range", [False, True])
def test_rpa_limit(
    solver: ExcitonSolver,
    mask: np.ndarray,
    block_sizes: np.ndarray,
    g_greater: DSDBSparse,
    g_lesser: DSDBSparse,
    monkeypatch: pytest.MonkeyPatch,
    long_range: bool,
):
    """Tests the screened interaction against the RPA.

    Without the screened interaction in the kernel, only the diagonal
    pairs are coupled and the BSE reduces to the RPA with the
    polarization of both spins, $P_{ij} = 2 \\, L^0_{(ii),(jj)}$:

    $$
    W^\\lessgtr = V \\, (1 - P^R V)^{-1} \\, P^\\lessgtr \\,
        (1 - P^R V)^{-\\dagger} \\, V^\\dagger
    $$

    """
    pytest.importorskip("serinv")
    if solver.arrow_num_blocks < 1:
        pytest.skip("The BTA solve needs off-diagonal pairs.")
    rng = np.random.default_rng(9)
    num_sites = mask.shape[0]
    v = mask * (rng.random(mask.shape) + 0.5)
    v = v + v.T
    solver.coulomb_matrix = _create_matrix(v, block_sizes, None)
    unscreened = _create_matrix(v, block_sizes, None)
    unscreened.data[:] = 0.0
    if long_range:
        v = rng.random(mask.shape) + 0.5
        v = v + v.T
        solver.long_range_coulomb = get_device(v.astype(complex))

    # Keeps the polarization, i.e. the tip blocks of L0.
    polarization = {}
    free_L0 = solver._free_L0_bta
    reorder = get_host(solver.permuted_sparsity.row)[:num_sites]

    def _keep_polarization():
        for name in ("lesser", "greater", "r"):
            matrix = getattr(solver, f"L0_{name}_bta")
            tip = np.zeros((NUM_EXCITON_ENERGIES, num_sites, num_sites), dtype=complex)
            for ie in range(NUM_EXCITON_ENERGIES):
                # NOTE: The polarization of both spins.
                tip[ie][np.ix_(reorder, reorder)] = solver.spin_deg * get_host(
                    matrix.stack[ie].blocks[0, 0]
                )
            polarization[name] = tip
        free_L0()

    monkeypatch.setattr(solver, "_free_L0_bta", _keep_polarization)

    w_lesser = _create_g(mask, block_sizes, None, seed=7)
    w_greater = _create_g(mask, block_sizes, None, seed=8)
    solver.solve(g_greater, g_lesser, unscreened, out=(w_lesser, w_greater))

    for name, w in (("lesser", w_lesser), ("greater", w_greater)):
        dense = np.asarray(get_host(w.to_dense()))
        for ie in range(NUM_EXCITON_ENERGIES):
            x = np.linalg.inv(np.eye(num_sites) - polarization["r"][ie] @ v)
            reference = v @ x @ polarization[name][ie] @ x.conj().T @ v.conj().T
            reference = mask * (reference - reference.conj().T) / 2
            assert np.abs(reference).max() > 0
            assert np.allclose(dense[ie], reference)


def test_full_kernel(
    solver: ExcitonSolver,
    mask: np.ndarray,
    block_sizes: np.ndarray,
    g_greater: DSDBSparse,
    g_lesser: DSDBSparse,
    monkeypatch: pytest.MonkeyPatch,
):
    """Tests the screened interaction with the full kernel.

    The BTA solve is compared to the dense solve in the pair basis,

    $$
    L^\\lessgtr = (1 - L^{0,R} K)^{-1} \\, L^{0,\\lessgtr} \\,
        (1 - L^{0,R} K)^{-\\dagger},
    $$

    whose diagonal pairs give the screened interaction
    $W^\\lessgtr_{ij} = 2 \\sum_{kl} V_{ik} L^\\lessgtr_{(kk),(ll)} V^*_{jl}$.

    """
    pytest.importorskip("serinv")
    if solver.arrow_num_blocks < 1:
        pytest.skip("The BTA solve needs off-diagonal pairs.")
    rng = np.random.default_rng(10)
    num_sites = mask.shape[0]
    v = mask * (rng.random(mask.shape) + 0.5)
    v = v + v.T
    w = mask * (rng.random(mask.shape) + 0.5)
    w = w + w.T
    solver.coulomb_matrix = _create_matrix(v, block_sizes, None)
    static = _create_matrix(w, block_sizes, None)

    # Keeps the dense L0 and kernel in the BTA ordering.
    dense = {}
    free_L0 = solver._free_L0_bta

    def _keep_dense():
        for name in ("lesser", "greater", "r"):
            matrix = getattr(solver, f"L0_{name}_bta")
            dense[name] = np.asarray(get_host(matrix.to_dense()))
        free_L0()

    monkeypatch.setattr(solver, "_free_L0_bta", _keep_dense)

    w_lesser = _create_g(mask, block_sizes, None, seed=7)
    w_greater = _create_g(mask, block_sizes, None, seed=8)
    solver.solve(g_greater, g_lesser, static, out=(w_lesser, w_greater))

    kernel = np.zeros((solver.bta_totalsize,) * 2, dtype=complex)
    kernel[: solver.size, : solver.size] = get_host(solver.kernel_bta.toarray())
    # The off-diagonal pairs contribute.
    assert np.abs(np.diag(kernel)[num_sites:]).max() > 0

    reorder = get_host(solver.permuted_sparsity.row)[:num_sites]
    for name, matrix in (("lesser", w_lesser), ("greater", w_greater)):
        result = np.asarray(get_host(matrix.to_dense()))
        for ie in range(NUM_EXCITON_ENERGIES):
            x = np.linalg.inv(np.eye(solver.bta_totalsize) - dense["r"][ie] @ kernel)
            pair = x @ dense[name][ie] @ x.conj().T
            p2 = np.zeros((num_sites, num_sites), dtype=complex)
            p2[np.ix_(reorder, reorder)] = pair[:num_sites, :num_sites]
            reference = solver.spin_deg * v @ p2 @ v.conj().T
            reference = mask * (reference - reference.conj().T) / 2
            assert np.abs(reference).max() > 0
            assert np.allclose(result[ie], reference)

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
        x = np.linalg.inv(np.eye(solver.bta_totalsize) - dense["r"][ie] @ kernel)
        pair = x @ dense["r"][ie]
        p2 = np.zeros((num_sites, num_sites), dtype=complex)
        p2[np.ix_(reorder, reorder)] = pair[:num_sites, :num_sites]
        assert np.abs(p2).max() > 0
        assert np.allclose(response[ie], p2)
        reference = -14.399645 * solver.spin_deg * centered.T @ p2 @ centered
        assert np.allclose(polarizability[ie], reference)


@pytest.mark.parametrize("kpoint_grid", [(1, 4, 1), (1, 1, 2), (1, 3, 3)])
def test_kpoints_are_not_supported(
    kpoint_grid: tuple[int, int, int], capsys: pytest.CaptureFixture
):
    """Tests that the solver stops with a warning if there are k-points."""
    config = SimpleNamespace(device=SimpleNamespace(kpoint_grid=kpoint_grid))
    # NOTE: The solver has to stop before it touches the device.
    with pytest.raises(NotImplementedError, match="does not support k-points"):
        ExcitonSolver(config, None, xp.arange(3.0), xp.arange(7.0))
    if comm.rank == 0:
        assert "WARNING" in capsys.readouterr().out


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

    # A smaller block size would not hold all the elements.
    if solver.arrow_blocksize > 1:
        smaller = solver.arrow_blocksize - 1
        block_row = (pair_row[in_arrow] - solver.tipsize) // smaller
        block_col = (pair_col[in_arrow] - solver.tipsize) // smaller
        assert (np.abs(block_row - block_col) > 1).any()


@pytest.mark.parametrize("num_blocks", [3, 5])
def test_copy_boundary_blocks(num_blocks: int):
    """Tests that the boundary blocks are the periodic continuation."""
    size = 2
    n = num_blocks * size
    rng = np.random.default_rng(3)
    a = rng.random((n, n)) + 1j * rng.random((n, n))
    a = (a - a.conj().T) / 2
    original = a.copy()
    offsets = np.arange(num_blocks + 1) * size

    _copy_boundary_blocks(a, offsets)

    def block(m, i, j):
        return m[i * size : (i + 1) * size, j * size : (j + 1) * size]

    last = num_blocks - 1
    for i in range(num_blocks):
        for j in range(num_blocks):
            if abs(i - j) >= last - 1:
                continue
            # The nearest interior block on the same block diagonal.
            shift = 1 if 0 in (i, j) else -1 if last in (i, j) else 0
            expected = block(original, i + shift, j + shift)
            assert np.allclose(block(a, i, j), expected), (i, j)
    # The corners are kept, and the blocks next to them have no interior
    # block on their diagonal, so they are continued from each other.
    assert np.allclose(block(a, 0, last), block(original, 0, last))
    assert np.allclose(block(a, last, 0), block(original, last, 0))
    assert np.allclose(block(a, last, 1), block(a, last - 1, 0))
    assert np.allclose(block(a, 1, last), block(a, 0, last - 1))
    # The skew-hermitian symmetry is kept.
    assert np.allclose(a, -a.conj().T)


def test_copy_boundary_blocks_needs_equal_blocks():
    """Tests that unequal or too few blocks are refused."""
    with pytest.raises(ValueError):
        _copy_boundary_blocks(np.zeros((5, 5)), np.array([0, 2, 3, 5]))
    with pytest.raises(ValueError):
        _copy_boundary_blocks(np.zeros((4, 4)), np.array([0, 2, 4]))
