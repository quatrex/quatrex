# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Unit tests for QTBM spill-over error checking and helpers."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI
from mpi4py.MPI import COMM_WORLD as global_comm

from qttools import sparse, xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.csx import CSX
from qttools.datastructures.dcsx import DCSX
from qttools.utils.mpi_utils import get_section_sizes
from quatrex.contact.qtbm import OBCResult
from quatrex.core.config import QTBMConfig
from quatrex.core.qtbm import QTBM


@pytest.fixture(autouse=True, scope="module", params=[3, 1])
def configure_comm(request):
    """Configures comm.block for both distributed and single-rank tests."""
    block_comm_size = request.param
    if global_comm.size < block_comm_size:
        pytest.skip(
            f"Skipping test for block_comm_size={block_comm_size} "
            f"with global_comm.size={global_comm.size}."
        )
    comm.configure(block_comm_size=block_comm_size, override=True)


@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
def test_spmm(dtype):
    """Verifies QTBM._spmm for both real and complex CSX matrices."""
    rng = xp.random.default_rng(seed=7)
    n_rows, n_cols, n_modes = 8, 10, 4
    mat_dense = rng.random((n_rows, n_cols))
    if dtype == xp.complex128:
        mat_dense = mat_dense + 1j * rng.random((n_rows, n_cols))
    mat_dense = mat_dense.astype(dtype, copy=False)

    rhs = (rng.random((n_cols, n_modes)) + 1j * rng.random((n_cols, n_modes))).astype(
        xp.complex128, copy=False
    )

    csx = CSX.from_sparray(sparse.coo_matrix(mat_dense), symmetry=None)
    result = QTBM._spmm(csx, rhs)
    expected = mat_dense @ rhs

    assert result.dtype == xp.complex128
    assert xp.allclose(result, expected, atol=1e-12, rtol=1e-12)


class _DummyContact:
    """Minimal contact double implementing the interface used by spillover checks."""

    def __init__(
        self,
        name: str,
        orbital_indices: np.ndarray,
        coupling_matrix: sparse.csr_matrix,
        row_offsets: np.ndarray,
    ):
        self.name = name
        self.orbital_indices = xp.asarray(orbital_indices, dtype=xp.int64)
        self.transverse_repetition_grid = (1, 1)
        self._coupling_matrix = coupling_matrix

        start = int(row_offsets[comm.block.rank])
        end = int(row_offsets[comm.block.rank + 1])
        mask = (self.orbital_indices >= start) & (self.orbital_indices < end)
        self.local_orbital_indices = self.orbital_indices[mask] - start
        self.local_contact_positions = xp.flatnonzero(mask)

        self.comm = None
        color = 1 if len(self.local_orbital_indices) > 0 else MPI.UNDEFINED
        sub_mpi = comm.block._mpi_comm.Split(color, comm.block.rank)
        if sub_mpi != MPI.COMM_NULL:
            self.comm = _SubCommunicator(sub_mpi, comm.block._backend)

    def get_coupling_matrix(self, matrix: DCSX, kpoint) -> sparse.csr_matrix:
        assert matrix.symmetry is None
        return self._coupling_matrix


def _build_spillover_fixture(dtype, low_rank_obc: bool, threshold: float):
    """Builds a distributed hermitian DCSX bare matrix, dummy contact, OBCResult,
    and an exact boundary-consistent wavefunction phi_local."""
    rng = xp.random.default_rng(seed=123)
    n_orb = 12
    n_modes = 3

    # Build a global Hermitian (or real symmetric) sparse matrix M.
    a = rng.random((n_orb, n_orb))
    if dtype == xp.complex128:
        a = a + 1j * rng.random((n_orb, n_orb))
    m_full = (0.5 * (a + a.conj().T)).astype(dtype, copy=False)

    # Partition rows across comm.block (host-side index bookkeeping).
    section_sizes, _ = get_section_sizes(n_orb, comm.block.size)
    row_offsets = np.hstack(([0], np.cumsum(section_sizes)))
    start = int(row_offsets[comm.block.rank])
    end = int(row_offsets[comm.block.rank + 1])

    # Store upper triangle as hermitian DCSX (matching QTBM.bare_system_matrix).
    m_upper = xp.triu(m_full)
    m_local_sp = sparse.coo_matrix(m_upper[start:end, :])
    bare_dcsx = DCSX.from_sparray(m_local_sp, symmetry="hermitian", allocate=True)

    # Contact spanning orbitals 2..8 so it crosses rank boundaries when block size > 1.
    contact_orbs = np.arange(2, 8, dtype=np.int64)
    n_c = len(contact_orbs)

    # Invertible coupling matrix M_01.
    m01_dense = (rng.random((n_c, n_c)) + 1j * rng.random((n_c, n_c))).astype(
        xp.complex128, copy=False
    )
    m01_dense += 4.0 * xp.eye(n_c, dtype=xp.complex128)
    m01_sparse = sparse.csr_matrix(m01_dense)

    contact = _DummyContact("source", contact_orbs, m01_sparse, row_offsets)

    # Choose an arbitrary global wavefunction phi_full.
    phi_full = (
        rng.random((n_orb, n_modes)) + 1j * rng.random((n_orb, n_modes))
    ).astype(xp.complex128, copy=False)
    phi_local = phi_full[start:end, :].copy()

    # Construct OBCResult such that (M @ phi_full)[contact_orbs] + M_01 @ phi_cont == 0.
    m_phi_contact = (m_full @ phi_full)[contact.orbital_indices, :]
    phi_cont_exact = xp.linalg.solve(m01_dense, -m_phi_contact)

    # Split phi_cont_exact = b_injected + reflected_part.
    if low_rank_obc:
        phi_ref = xp.eye(n_c, dtype=xp.complex128)
        eig_ref = xp.full((n_c,), 2.0 + 0.5j, dtype=xp.complex128)
        phi_inv_ref = xp.eye(n_c, dtype=xp.complex128)
        reflected_part = phi_ref @ (
            xp.diag(1 / eig_ref) @ (phi_inv_ref @ phi_full[contact.orbital_indices, :])
        )
        b_injected = phi_cont_exact - reflected_part
        obc_result = OBCResult(
            injection=[xp.zeros((n_c, n_modes), dtype=xp.complex128)],
            b_injected=[b_injected],
            reflection=[xp.zeros((n_c, n_c), dtype=xp.complex128)],
            phi_reflected=[phi_ref],
            eig_reflected=[eig_ref],
            phi_inv_reflected=[phi_inv_ref],
        )
    else:
        bloch_mat = 0.25 * xp.eye(n_c, dtype=xp.complex128)
        reflected_part = bloch_mat @ phi_full[contact.orbital_indices, :]
        b_injected = phi_cont_exact - reflected_part
        obc_result = OBCResult(
            injection=[xp.zeros((n_c, n_modes), dtype=xp.complex128)],
            b_injected=[b_injected],
            bloch_k={(0.0, 0.0): bloch_mat[xp.newaxis, :, :]},
        )

    # Create a bare QTBM instance bypassing __init__.
    qtbm = QTBM.__new__(QTBM)
    qtbm.low_rank_obc = low_rank_obc
    qtbm.bare_system_matrix = bare_dcsx
    qtbm.device = SimpleNamespace(contacts=[contact])
    qtbm.config = SimpleNamespace(
        qtbm=QTBMConfig(
            low_rank_obc=low_rank_obc,
            check_spillover_error=True,
            spillover_error_threshold=threshold,
        )
    )

    # For non-low-rank mode, _check_spillover_error reallocates and calls
    # _assemble_bare_system_matrix; stub it to restore the saved upper-triangle data.
    saved_data = bare_dcsx.data.copy()

    def _assemble_stub(kpoint, energy):
        qtbm.bare_system_matrix.data = saved_data

    qtbm._assemble_bare_system_matrix = _assemble_stub

    if not low_rank_obc:
        qtbm.bare_system_matrix.free_data()

    obc_results = {contact: obc_result} if contact.comm is not None else {}

    return qtbm, contact, phi_local, obc_results


@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("low_rank_obc", [False, True])
def test_check_spillover_error_exact_no_warning(dtype, low_rank_obc):
    """Exact boundary-consistent solution yields ~0 error and emits no warning."""
    qtbm, contact, phi_local, obc_results = _build_spillover_fixture(
        dtype=dtype, low_rank_obc=low_rank_obc, threshold=1e-6
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        errors = qtbm._check_spillover_error(
            phi=phi_local,
            local_energy_ind=0,
            obc_results=obc_results,
            kpoint=(0.0, 0.0, 0.0),
            kpoint_ind=0,
            energy=0.5,
        )

    assert len(caught) == 0
    if contact.comm is not None:
        assert contact in errors
        assert errors[contact] < 1e-12
    else:
        assert errors == {}


@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("low_rank_obc", [False, True])
def test_check_spillover_error_perturbed_warns_on_contact_root(dtype, low_rank_obc):
    """Perturbed wavefunction emits RuntimeWarning only on contact.comm.rank == 0."""
    threshold = 1e-6
    qtbm, contact, phi_local, obc_results = _build_spillover_fixture(
        dtype=dtype, low_rank_obc=low_rank_obc, threshold=threshold
    )

    # Perturb wavefunction so the boundary residual exceeds threshold.
    phi_perturbed = phi_local + 1e-2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        errors = qtbm._check_spillover_error(
            phi=phi_perturbed,
            local_energy_ind=0,
            obc_results=obc_results,
            kpoint=(0.0, 0.0, 0.0),
            kpoint_ind=0,
            energy=0.5,
        )

    if contact.comm is not None:
        assert errors[contact] > threshold
        if contact.comm.rank == 0:
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)
            msg = str(caught[0].message)
            assert "source" in msg
            assert f"{errors[contact]:.3e}" in msg
        else:
            assert len(caught) == 0
    else:
        assert len(caught) == 0
