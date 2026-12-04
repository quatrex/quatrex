# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the abstract base class for wave function solvers."""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Self

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator

MATRIX_DTYPES = (
    xp.dtype("float32"),
    xp.dtype("float64"),
    xp.dtype("complex64"),
    xp.dtype("complex128"),
)
MATRIX_PROPERTIES = (
    "general",
    "symmetric_indefinite",
    "symmetric_positive_definite",
    "hermitian_indefinite",
    "hermitian_positive_definite",
)
MATRIX_VIEWS = ("full", "upper", "lower")


class SolverState(Enum):
    """Lifecycle state of a wave function solver."""

    UNINITIALIZED = "uninitialized"
    ANALYZED = "analyzed"
    FACTORIZED = "factorized"


class WFSolver(ABC):
    """Abstract base class for wave function solvers.

    Solvers follow an explicit three-phase lifecycle:

    1. :meth:`analyze`: symbolic analysis / ordering of the sparsity
       pattern (a no-op for solvers without a separate analysis phase).
    2. :meth:`factorize`: numerical factorization (or matrix binding for
       solvers without a standalone factorization phase).
    3. :meth:`solve`: triangular / back-substitution solve for one or
       more right-hand sides.

    Calling :meth:`factorize` before :meth:`analyze`, or :meth:`solve`
    before :meth:`factorize`, raises a :class:`RuntimeError`.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        ``xp.dtype("complex128")``.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Must be
        one of :data:`MATRIX_PROPERTIES`. Default is ``"general"``.
    matrix_view : str, optional
        Sparsity view of the system matrix (``"full"``, ``"upper"``, or
        ``"lower"``). Default is ``"full"``.
    comm : _SubCommunicator, optional
        The communicator for distributed solves. Must be provided
        together with ``local_rows``.
    local_rows : tuple[int, int], optional
        Exclusive ``(start_row, end_row)`` range owned by this rank for
        distributed solves. Must be provided together with ``comm``.

    """

    supports_analysis: bool = False
    supports_factorization: bool = False
    supports_distributed: bool = False
    preferred_format: str = "csr"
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
        """Initializes the wave function solver."""
        if (comm is None) != (local_rows is None):
            raise ValueError(
                "Both 'comm' and 'local_rows' must be provided together or not at all."
            )

        matrix_dtype = xp.dtype(matrix_dtype)

        if matrix_dtype not in MATRIX_DTYPES:
            raise ValueError(
                f"Invalid matrix dtype '{matrix_dtype}'. "
                f"Valid options are: {MATRIX_DTYPES}"
            )
        if matrix_dtype not in self.valid_dtypes:
            raise ValueError(
                f"Matrix dtype '{matrix_dtype}' is not supported by "
                f"{type(self).__name__}. Valid options are: {self.valid_dtypes}"
            )

        if matrix_property not in MATRIX_PROPERTIES:
            raise ValueError(
                f"Invalid matrix property '{matrix_property}'. "
                f"Valid options are: {MATRIX_PROPERTIES}"
            )
        if matrix_property not in self.valid_properties:
            raise ValueError(
                f"Matrix property '{matrix_property}' is not supported by "
                f"{type(self).__name__}. Valid options are: {self.valid_properties}"
            )

        if matrix_view not in MATRIX_VIEWS:
            raise ValueError(
                f"Invalid matrix view '{matrix_view}'. "
                f"Valid options are: {MATRIX_VIEWS}"
            )
        if matrix_view not in self.valid_views:
            raise ValueError(
                f"Matrix view '{matrix_view}' is not supported by "
                f"{type(self).__name__}. Valid options are: {self.valid_views}"
            )

        if matrix_view != "full" and matrix_property == "general":
            raise ValueError(
                f"Matrix view '{matrix_view}' is not compatible with "
                "matrix property 'general'."
            )

        if matrix_property.startswith("hermitian") and not xp.issubdtype(
            matrix_dtype, xp.complexfloating
        ):
            raise ValueError(
                f"Matrix property '{matrix_property}' requires a complex "
                f"matrix dtype, got '{matrix_dtype}'."
            )

        if matrix_property == "symmetric_positive_definite" and xp.issubdtype(
            matrix_dtype, xp.complexfloating
        ):
            raise ValueError(
                f"Matrix property '{matrix_property}' requires a real "
                f"matrix dtype, got '{matrix_dtype}'. Use "
                "'hermitian_positive_definite' for complex matrices."
            )

        self._distributed = (
            comm is not None and comm.size > 1 and local_rows is not None
        )
        if self._distributed and not self.supports_distributed:
            raise ValueError(
                f"{type(self).__name__} solver does not support distributed solves."
            )

        self.matrix_dtype = matrix_dtype
        self.matrix_property = matrix_property
        self.matrix_view = matrix_view
        self._comm = comm
        self._local_rows = local_rows
        self._state = SolverState.UNINITIALIZED

    @property
    def state(self) -> SolverState:
        """Current lifecycle state of the solver."""
        return self._state

    @property
    def is_analyzed(self) -> bool:
        """Whether symbolic analysis has been completed."""
        return self._state in (SolverState.ANALYZED, SolverState.FACTORIZED)

    @property
    def is_factorized(self) -> bool:
        """Whether numerical factorization has been completed."""
        return self._state is SolverState.FACTORIZED

    def analyze(self, a: sparse.spmatrix) -> None:
        """Performs symbolic analysis of the sparse system matrix.

        Calling ``analyze`` invalidates any previous numerical
        factorization and transitions the solver to
        :attr:`SolverState.ANALYZED`.

        Parameters
        ----------
        a : sparse.spmatrix
            The sparse system matrix.

        """
        if a.dtype != self.matrix_dtype:
            raise ValueError(
                f"Data type of a ({a.dtype}) does not match the solver's "
                f"matrix_dtype ({self.matrix_dtype})."
            )
        self._state = SolverState.UNINITIALIZED
        self._analyze(a)
        self._state = SolverState.ANALYZED

    def factorize(self, a: sparse.spmatrix) -> None:
        """Performs numerical factorization of the sparse system matrix.

        Requires :meth:`analyze` to have been called first. Transitions
        the solver to :attr:`SolverState.FACTORIZED`.

        Parameters
        ----------
        a : sparse.spmatrix
            The sparse system matrix.

        """
        if not self.is_analyzed:
            raise RuntimeError(
                f"{type(self).__name__} must be analyzed before factorizing. "
                "Call analyze(a) first."
            )
        if a.dtype != self.matrix_dtype:
            raise ValueError(
                f"Data type of a ({a.dtype}) does not match the solver's "
                f"matrix_dtype ({self.matrix_dtype})."
            )
        self._state = SolverState.ANALYZED
        self._factorize(a)
        self._state = SolverState.FACTORIZED

    def solve(self, b: NDArray) -> NDArray:
        """Solves the factorized sparse linear system for ``b``.

        Requires :meth:`factorize` to have been called first.

        Parameters
        ----------
        b : NDArray
            Right-hand side vector or matrix of shape ``(n,)`` or
            ``(n, m)``.

        Returns
        -------
        x : NDArray
            Solution array with the same shape as ``b``.

        """
        if not self.is_factorized:
            raise RuntimeError(
                f"{type(self).__name__} must be factorized before solving. "
                "Call analyze(a) and factorize(a) first."
            )
        if b.dtype != self.matrix_dtype:
            raise ValueError(
                f"Data type of b ({b.dtype}) does not match the solver's "
                f"matrix_dtype ({self.matrix_dtype})."
            )
        if b.ndim not in (1, 2):
            raise ValueError(
                f"Right-hand side b has invalid number of dimensions {b.ndim}. "
                "Expected 1 or 2 dimensions."
            )
        return self._solve(b)

    def reset(self) -> None:
        """Resets analysis and factorization state to UNINITIALIZED."""
        self._reset()
        self._state = SolverState.UNINITIALIZED

    def close(self) -> None:
        """Releases any native resources held by the solver."""
        self.reset()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _analyze(self, a: sparse.spmatrix) -> None:
        """Backend-specific symbolic analysis hook (default no-op)."""

    @abstractmethod
    def _factorize(self, a: sparse.spmatrix) -> None:
        """Backend-specific numerical factorization hook."""
        ...

    @abstractmethod
    def _solve(self, b: NDArray) -> NDArray:
        """Backend-specific solve hook."""
        ...

    def _reset(self) -> None:
        """Backend-specific reset hook (default no-op)."""
