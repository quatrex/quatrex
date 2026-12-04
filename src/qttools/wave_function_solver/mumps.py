# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the MUMPS wave function solver."""

try:
    import mumps

    mumps_available = True

except ImportError:
    mumps_available = False

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import SolverState, WFSolver

profiler = Profiler()


class MUMPS(WFSolver):
    """Wave function solver using MUMPS for sparse matrix solving.

    This solver uses MUMPS to solve sparse linear systems on the CPU.
    Symbolic analysis is performed in :meth:`analyze` and reused across
    subsequent :meth:`factorize` calls until :meth:`analyze` or
    :meth:`reset` is called again.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        ``xp.dtype("complex128")``.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. MUMPS
        currently only supports ``"general"``. Default is ``"general"``.
    matrix_view : str, optional
        Sparsity view of the system matrix. MUMPS currently only
        supports ``"full"``. Default is ``"full"``.
    comm : _SubCommunicator, optional
        Communicator (only single-rank supported).
    local_rows : tuple[int, int], optional
        Local row range (only single-rank supported).
    ordering : str, optional
        The ordering method to use for the matrix factorization. Valid
        options are ``'amd'``, ``'amf'``, ``'scotch'``, ``'pord'``,
        ``'metis'``, ``'qamd'``, and ``'auto'``. Default is ``'metis'``.
    verbose : bool, optional
        If True, enable verbose output from MUMPS. Default is False.

    """

    supports_analysis: bool = True
    supports_factorization: bool = True
    supports_distributed: bool = False
    preferred_format: str = "coo"
    valid_dtypes: tuple[xp.dtype, ...] = (xp.dtype("float64"), xp.dtype("complex128"))
    valid_properties: tuple[str, ...] = ("general",)
    valid_views: tuple[str, ...] = ("full",)

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
        ordering: str = "metis",
        verbose: bool = False,
    ) -> None:
        """Initializes the MUMPS wave function solver."""
        if not mumps_available:
            raise ImportError(
                "python-mumps is not available. "
                "Please install it to use this solver."
            )
        if xp.__name__ != "numpy":
            raise ValueError("MUMPS solver requires numpy backend.")

        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        if ordering not in mumps.orderings:
            raise ValueError(
                f"Invalid ordering '{ordering}'. "
                f"Valid options are: {mumps.orderings}"
            )

        self.ordering = ordering
        self.verbose = verbose
        self._context = None

    def _analyze(self, a: sparse.spmatrix) -> None:
        """Performs symbolic analysis of ``a`` using MUMPS."""
        with profiler.profile_range("MUMPS: analysis", level="default"):
            self._reset()
            self._context = mumps.Context(verbose=self.verbose)
            self._context.analyze(a, ordering=self.ordering)

    def _factorize(self, a: sparse.spmatrix) -> None:
        """Performs numerical factorization of ``a`` using MUMPS."""
        with profiler.profile_range("MUMPS: factorization", level="default"):
            self._context.factor(a, ordering=self.ordering, reuse_analysis=True)

    @profiler.profile("MUMPS: solve", level="default")
    def _solve(self, b: NDArray) -> NDArray:
        """Solves the factorized system for ``b`` using MUMPS."""
        return self._context.solve(b)

    def _reset(self) -> None:
        """Releases the MUMPS context."""
        if getattr(self, "_context", None) is not None:
            if hasattr(self._context, "destroy"):
                self._context.destroy()
            self._context = None

    def close(self) -> None:
        """Releases all MUMPS resources held by the solver."""
        self._reset()
        self._state = SolverState.UNINITIALIZED
