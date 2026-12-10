# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the PARDISO wave function solver."""

try:
    from pydiso.mkl_solver import MATRIX_TYPES, MKLPardisoSolver

    pardiso_available = True

except ImportError:
    pardiso_available = False

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import MATRIX_PROPERTIES, SolverState, WFSolver

profiler = Profiler()

_PARDISO_MATRIX_TYPES: dict[tuple[bool, str], str] = {
    (False, "general"): "real_nonsymmetric",
    (False, "symmetric_positive_definite"): "real_symmetric_positive_definite",
    (False, "symmetric_indefinite"): "real_symmetric_indefinite",
    (True, "general"): "complex_nonsymmetric",
    (True, "symmetric_indefinite"): "complex_symmetric",
    (True, "hermitian_positive_definite"): "complex_hermitian_positive_definite",
    (True, "hermitian_indefinite"): "complex_hermitian_indefinite",
}


class PARDISO(WFSolver):
    """Wave function solver using Intel MKL PARDISO for sparse direct
    solves.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix (`float64` or `complex128`).
        Default is `xp.dtype("complex128")`.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is `"general"`.
    matrix_view : str, optional
        Sparsity view of the system matrix (`"full"` for general
        matrices, `"upper"` for symmetric/Hermitian matrices). Default
        is `"full"`.
    comm : _SubCommunicator, optional
        Communicator (only single-rank supported).
    local_rows : tuple[int, int], optional
        Local row range (only single-rank supported).
    verbose : bool, optional
        If True, enable verbose output from PARDISO. Default is False.

    """

    supports_analysis: bool = True
    supports_factorization: bool = True
    supports_distributed: bool = False
    preferred_format: str = "csr"
    valid_dtypes: tuple[xp.dtype, ...] = (xp.dtype("float64"), xp.dtype("complex128"))
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full", "upper")

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
        verbose: bool = False,
    ) -> None:
        """Initializes the PARDISO wave function solver."""
        if not pardiso_available:
            raise ImportError(
                "pydiso is not available. Please install it to use this solver."
            )
        if xp.__name__ != "numpy":
            raise ValueError("PARDISO solver requires numpy backend.")

        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        if self.matrix_property != "general" and self.matrix_view != "upper":
            raise ValueError(
                "Invalid matrix_view: 'full' is not valid for symmetric or "
                "Hermitian matrices in PARDISO solver. Use 'upper' instead."
            )

        is_complex = bool(xp.issubdtype(self.matrix_dtype, xp.complexfloating))
        pardiso_type = _PARDISO_MATRIX_TYPES.get((is_complex, self.matrix_property))
        if pardiso_type is None or pardiso_type not in MATRIX_TYPES:
            # NOTE: The matrix view option is not explicitely passed to
            # PARDISO. For matrices with symmetric structure, the solver
            # always uses the upper triangular part, so this is just a
            # hint to the user.
            raise ValueError(
                f"Unsupported combination of matrix_dtype='{self.matrix_dtype}' "
                f"and matrix_property='{self.matrix_property}' for PARDISO."
            )

        self._pardiso_matrix_type = pardiso_type
        self.verbose = verbose
        self._context = None

    def _analyze(self, a: sparse.spmatrix) -> None:
        """Performs symbolic analysis of `a` using PARDISO."""
        with profiler.profile_range("PARDISO: analysis", level="default"):
            self._reset()
            self._context = MKLPardisoSolver(
                a,
                matrix_type=self._pardiso_matrix_type,
                factor=False,
                verbose=self.verbose,
            )

    def _factorize(self, a: sparse.spmatrix) -> None:
        """Performs numerical factorization of `a` using PARDISO."""
        with profiler.profile_range("PARDISO: factorization", level="default"):
            self._context.refactor(a)

    @profiler.profile("PARDISO: solve", level="default")
    def _solve(self, b: NDArray) -> NDArray:
        """Solves the factorized system for `b` using PARDISO."""
        return self._context.solve(b)

    def _reset(self) -> None:
        """Releases the cached PARDISO solver context."""
        if getattr(self, "_context", None) is not None:
            if hasattr(self._context, "close"):
                self._context.close()
            self._context = None

    def close(self) -> None:
        """Releases all PARDISO resources held by the solver."""
        self._reset()
        self._state = SolverState.UNINITIALIZED
