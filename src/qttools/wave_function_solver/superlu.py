# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the SuperLU wave function solver."""

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import (
    MATRIX_DTYPES,
    MATRIX_PROPERTIES,
    WFSolver,
)

profiler = Profiler()

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse import linalg
else:
    from scipy.sparse import linalg


class SuperLU(WFSolver):
    """Wave function solver using SuperLU decomposition.

    This solver uses SuperLU on the CPU for factorization. Depending on
    the chosen array module, the solution phase is computed on the CPU
    or GPU.

    SuperLU does not expose a separate symbolic analysis phase;
    :meth:`analyze` is a no-op that transitions the solver state to
    :attr:`~qttools.wave_function_solver.solver.SolverState.ANALYZED`.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        ``xp.dtype("complex128")``.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is ``"general"``.
    matrix_view : str, optional
        Sparsity view of the system matrix. SuperLU only supports
        ``"full"``. Default is ``"full"``.
    comm : _SubCommunicator, optional
        Communicator (only single-rank supported).
    local_rows : tuple[int, int], optional
        Local row range (only single-rank supported).

    """

    supports_analysis: bool = False
    supports_factorization: bool = True
    supports_distributed: bool = False
    preferred_format: str = "csc"
    valid_dtypes: tuple[xp.dtype, ...] = MATRIX_DTYPES
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full",)

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
    ) -> None:
        """Initializes the SuperLU wave function solver."""
        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )
        self._lu = None

    def _factorize(self, a: sparse.spmatrix) -> None:
        """Computes the LU decomposition of ``a``."""
        with profiler.profile_range("SuperLU: factorization", level="default"):
            self._lu = linalg.splu(a)

    @profiler.profile("SuperLU: solve", level="default")
    def _solve(self, b: NDArray) -> NDArray:
        """Solves the factorized system for ``b``."""
        return self._lu.solve(b)

    def _reset(self) -> None:
        """Releases the cached LU factorization."""
        self._lu = None
