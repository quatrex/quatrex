# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes a mock distributed wave function solver."""

import warnings

import numpy as np

from qttools import NDArray, sparse, xp
from qttools.comm import comm as quatrex_comm
from qttools.comm.comm import _SubCommunicator
from qttools.wave_function_solver.solver import (
    MATRIX_DTYPES,
    MATRIX_PROPERTIES,
    SolverState,
    WFSolver,
)


class Mock(WFSolver):
    """Mock wavefunction solver for when no real distributed solver is
    available.

    Note
    ----
    This solver only exists to allow for testing and development of
    distributed QTBM. It gathers the distributed matrix and right-hand
    side onto all ranks and delegates to the best available
    non-distributed solver.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        `xp.dtype("complex128")`.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is `"general"`.
    matrix_view : str, optional
        Sparsity view of the system matrix. Default is `"full"`.
    comm : _SubCommunicator, optional
        The communicator for distributed solves. Must be provided
        together with `local_rows`.
    local_rows : tuple[int, int], optional
        Exclusive `(start_row, end_row)` range owned by this rank for
        distributed solves. Must be provided together with `comm`.

    """

    supports_analysis: bool = False
    supports_factorization: bool = True
    supports_distributed: bool = True
    preferred_format: str = "csr"
    valid_dtypes: tuple[xp.dtype, ...] = MATRIX_DTYPES
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full", "upper", "lower")

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
    ) -> None:
        """Initializes the mock solver."""
        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        if quatrex_comm.rank == 0:
            warnings.warn(
                "Using Mock solver. This is a mock implementation "
                "and may not be very fast.",
                UserWarning,
            )

        from qttools.wave_function_solver.configure import (
            _select_non_distributed_solver_class,
        )

        solver_cls = _select_non_distributed_solver_class(
            matrix_dtype=self.matrix_dtype,
            matrix_property=self.matrix_property,
            matrix_view=self.matrix_view,
        )
        self._solver = solver_cls(
            matrix_dtype=self.matrix_dtype,
            matrix_property=self.matrix_property,
            matrix_view=self.matrix_view,
        )
        self._row_offsets: np.ndarray | None = None

    def _gather_matrix(self, a: sparse.spmatrix) -> sparse.spmatrix:
        """Gathers a row-partitioned sparse matrix across ranks."""
        if not self._distributed:
            return a

        a_coo = a.tocoo()
        local_length = np.array(a_coo.shape[0])
        recv_buffer = np.empty((self._comm.size,), dtype=local_length.dtype)
        self._comm.all_gather(local_length, recv_buffer, backend="device_mpi")
        row_offsets = np.array([0] + list(np.cumsum(recv_buffer)))
        self._row_offsets = row_offsets

        data = self._comm.all_gather_v(a_coo.data, axis=0)
        row_ind = self._comm.all_gather_v(
            a_coo.row + row_offsets[self._comm.rank], axis=0
        )
        col_ind = self._comm.all_gather_v(a_coo.col, axis=0)

        return sparse.csr_matrix(
            (data, (row_ind, col_ind)),
            shape=(int(row_offsets[-1]), a_coo.shape[1]),
        )

    def _factorize(self, a: sparse.spmatrix) -> None:
        """Gathers and factorizes the system matrix with the serial
        solver."""
        a_global = self._gather_matrix(a)
        fmt = self._solver.preferred_format
        if a_global.format != fmt:
            a_global = a_global.asformat(fmt)
        # Re-analyze on each factorize because gathered buffers have new
        # addresses.
        self._solver.analyze(a_global)
        self._solver.factorize(a_global)

    def _solve(self, b: NDArray) -> NDArray:
        """Gathers the RHS, solves serially, and slices local rows."""
        if self._distributed:
            b = self._comm.all_gather_v(b, axis=0)

        out = self._solver.solve(b)

        if self._distributed:
            start = self._row_offsets[self._comm.rank]
            stop = self._row_offsets[self._comm.rank + 1]
            out = out[start:stop]

        return out

    def _reset(self) -> None:
        """Resets the underlying serial solver and cached offsets."""
        self._row_offsets = None
        if getattr(self, "_solver", None) is not None:
            self._solver.reset()

    def close(self) -> None:
        """Releases resources held by the underlying serial solver."""
        self._row_offsets = None
        if getattr(self, "_solver", None) is not None:
            self._solver.close()
        self._state = SolverState.UNINITIALIZED
