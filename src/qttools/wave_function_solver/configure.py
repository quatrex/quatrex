# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes factory and auto-selection helpers for wave function solvers."""

from typing import Any

from qttools import xp
from qttools.comm import comm as quatrex_comm
from qttools.comm.comm import _SubCommunicator
from qttools.wave_function_solver.cudss import cuDSS, cudss_available
from qttools.wave_function_solver.mock import Mock
from qttools.wave_function_solver.mumps import MUMPS, mumps_available
from qttools.wave_function_solver.pardiso import PARDISO, pardiso_available
from qttools.wave_function_solver.petsc import PETSc, petsc_available
from qttools.wave_function_solver.solver import WFSolver
from qttools.wave_function_solver.superlu import SuperLU
from qttools.wave_function_solver.thomas import Thomas

_SOLVER_REGISTRY: dict[str, type[WFSolver]] = {
    "cudss": cuDSS,
    "mock": Mock,
    "mumps": MUMPS,
    "pardiso": PARDISO,
    "petsc": PETSc,
    "superlu": SuperLU,
    "thomas": Thomas,
}


def _solver_supports(
    solver_cls: type[WFSolver],
    dtype: xp.dtype | None,
    matrix_property: str | None,
    matrix_view: str | None,
) -> bool:
    """Checks whether `solver_cls` supports the requested matrix
    metadata.

    Parameters
    ----------
    solver_cls : type[WFSolver]
        The solver class to check.
    dtype : xp.dtype or None
        The data type of the system matrix.
    matrix_property : str or None
        Symmetry and definiteness property of the system matrix.
    matrix_view : str or None
        Sparsity view of the system matrix.

    Returns
    -------
    bool
        True if the solver class supports the requested matrix metadata,
        False otherwise.

    """
    if dtype is not None and dtype not in solver_cls.valid_dtypes:
        return False
    if (
        matrix_property is not None
        and matrix_property not in solver_cls.valid_properties
    ):
        return False
    if matrix_view is not None and matrix_view not in solver_cls.valid_views:
        return False
    if (
        solver_cls is PARDISO
        and matrix_property is not None
        and matrix_property != "general"
        and matrix_view not in (None, "upper")
    ):
        return False
    return True


def _select_distributed_solver_class(
    matrix_dtype: xp.dtype | type | str | None = None,
    matrix_property: str | None = None,
    matrix_view: str | None = None,
) -> type[WFSolver]:
    """Selects the best wave function solver class for distributed
    execution.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix.
    matrix_view : str, optional
        Sparsity view of the system matrix.

    Returns
    -------
    type[WFSolver]
        The selected solver class.

    """
    if not (cudss_available or petsc_available):
        raise ValueError(
            "Distributed execution requires cuDSS or PETSc to be available."
        )

    if xp.__name__ == "numpy":
        raise ValueError("Distributed CPU execution requires PETSc to be available.")

    dtype = xp.dtype(matrix_dtype) if matrix_dtype is not None else None
    candidates: list[type[WFSolver]] = []
    if xp.__name__ == "cupy" and cudss_available:
        candidates.append(cuDSS)
    if petsc_available:
        candidates.append(PETSc)

    # NOTE: This check should be redundant.
    if not candidates:
        raise ValueError(
            "Distributed execution requires cuDSS or PETSc to be available."
        )

    for solver_cls in candidates:
        if _solver_supports(solver_cls, dtype, matrix_property, matrix_view):
            return solver_cls

    raise ValueError(
        "No available distributed solver supports "
        f"matrix_dtype={matrix_dtype!r}, matrix_property={matrix_property!r}, "
        f"matrix_view={matrix_view!r}."
    )


def _select_non_distributed_solver_class(
    matrix_dtype: xp.dtype | type | str | None = None,
    matrix_property: str | None = None,
    matrix_view: str | None = None,
) -> type[WFSolver]:
    """Selects the best wave function solver class for serial
    execution.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix.
    matrix_view : str, optional
        Sparsity view of the system matrix.

    Returns
    -------
    type[WFSolver]
        The selected solver class.

    """
    dtype = xp.dtype(matrix_dtype) if matrix_dtype is not None else None
    candidates: list[type[WFSolver]] = []

    if xp.__name__ == "cupy":
        if cudss_available:
            candidates.append(cuDSS)
        candidates.append(SuperLU)
    else:
        if pardiso_available:
            candidates.append(PARDISO)
        if mumps_available:
            candidates.append(MUMPS)
        candidates.append(SuperLU)

    for solver_cls in candidates:
        if _solver_supports(solver_cls, dtype, matrix_property, matrix_view):
            return solver_cls

    raise ValueError(
        "No available serial solver supports "
        f"matrix_dtype={matrix_dtype!r}, matrix_property={matrix_property!r}, "
        f"matrix_view={matrix_view!r}."
    )


def resolve_solver_class(
    solver_name: str,
    comm: _SubCommunicator | None = None,
    matrix_dtype: xp.dtype | type | str | None = None,
    matrix_property: str | None = None,
    matrix_view: str | None = None,
) -> type[WFSolver]:
    """Resolves the concrete solver class that will handle matrix
    solves.

    Note
    ----
    For `"auto"`, this returns the solver class that auto-selection will
    pick for the active backend, communicator size, and matrix metadata.
    For `"mock"`, this returns the underlying serial solver class that
    `Mock` delegates to so callers can inspect its supported views and
    properties.

    Parameters
    ----------
    solver_name : str
        Name of the direct solver or `"auto"`.
    comm : _SubCommunicator, optional
        Communicator used to determine whether execution is distributed.
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix.
    matrix_view : str, optional
        Sparsity view of the system matrix.

    Returns
    -------
    type[WFSolver]
        The resolved solver class.

    """
    if solver_name == "auto":
        if comm is not None and comm.size > 1:
            return _select_distributed_solver_class(
                matrix_dtype=matrix_dtype,
                matrix_property=matrix_property,
                matrix_view=matrix_view,
            )
        return _select_non_distributed_solver_class(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
        )

    if solver_name == "mock":
        return _select_non_distributed_solver_class(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
        )

    if solver_name in _SOLVER_REGISTRY:
        return _SOLVER_REGISTRY[solver_name]

    raise ValueError(f"Unknown direct solver: '{solver_name}'.")


def configure_solver(
    solver_name: str,
    matrix_dtype: xp.dtype | type | str = xp.complex128,
    matrix_property: str = "general",
    matrix_view: str = "full",
    comm: _SubCommunicator | None = None,
    local_rows: tuple[int, int] | None = None,
    solver_options: dict[str, Any] | None = None,
) -> WFSolver:
    """Configures and instantiates a wave function solver.

    Parameters
    ----------
    solver_name : str
        Name of the direct solver: `"cudss"`, `"mock"`, `"mumps"`,
        `"pardiso"`, `"petsc"`, `"superlu"`, `"thomas"`, or `"auto"`.
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        `xp.dtype("complex128")`.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is `"general"`.
    matrix_view : str, optional
        Sparsity view of the system matrix. Default is `"full"`.
    comm : _SubCommunicator, optional
        Communicator for distributed solves. Must be provided together
        with `local_rows`.
    local_rows : tuple[int, int], optional
        Exclusive `(start_row, end_row)` range owned by this rank. Must
        be provided together with `comm`.
    solver_options : dict[str, Any], optional
        Additional backend-specific keyword arguments (for example,
        `{"petsc_options": {...}}` or `{"overwrite_b": True}`).

    Returns
    -------
    WFSolver
        The configured wave function solver instance.

    """
    opts = dict(solver_options) if solver_options is not None else {}

    inputs: dict[str, Any] = {
        "matrix_dtype": matrix_dtype,
        "matrix_property": matrix_property,
        "matrix_view": matrix_view,
        "comm": comm,
        "local_rows": local_rows,
    }

    if solver_name == "auto":
        solver_cls = resolve_solver_class(
            "auto",
            comm=comm,
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
        )
        if quatrex_comm.rank == 0:
            suffix = (
                " for distributed execution"
                if comm is not None and comm.size > 1
                else ""
            )
            print(
                f"Auto-selecting {solver_cls.__name__} solver{suffix}.",
                flush=True,
            )
        if solver_cls is not PETSc:
            opts.pop("petsc_options", None)
        return solver_cls(**inputs, **opts)

    if solver_name != "petsc":
        opts.pop("petsc_options", None)

    if solver_name in _SOLVER_REGISTRY:
        return _SOLVER_REGISTRY[solver_name](**inputs, **opts)

    raise ValueError(f"Unknown direct solver: '{solver_name}'.")
