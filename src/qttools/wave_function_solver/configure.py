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


def _select_distributed_solver_class() -> type[WFSolver]:
    """Selects the best wave function solver class for distributed execution."""
    if not (cudss_available or petsc_available):
        raise ValueError(
            "Distributed execution requires cuDSS or PETSc to be available."
        )

    if xp.__name__ == "cupy" and cudss_available:
        return cuDSS

    if not petsc_available:
        raise ValueError("Distributed CPU execution requires PETSc to be available.")

    return PETSc


def _select_non_distributed_solver_class(
    matrix_dtype: xp.dtype | type | str | None = None,
    matrix_property: str | None = None,
    matrix_view: str | None = None,
) -> type[WFSolver]:
    """Selects the best wave function solver class for serial execution."""
    if xp.__name__ == "cupy":
        if cudss_available:
            return cuDSS
        return SuperLU

    dtype = xp.dtype(matrix_dtype) if matrix_dtype is not None else None

    if pardiso_available:
        dtype_ok = dtype is None or dtype in PARDISO.valid_dtypes
        view_ok = matrix_view is None or matrix_view in PARDISO.valid_views
        prop_ok = (
            matrix_property is None
            or matrix_property == "general"
            or matrix_view in (None, "upper")
        )
        if dtype_ok and view_ok and prop_ok:
            return PARDISO

    if mumps_available:
        dtype_ok = dtype is None or dtype in MUMPS.valid_dtypes
        prop_ok = matrix_property is None or matrix_property in MUMPS.valid_properties
        view_ok = matrix_view is None or matrix_view in MUMPS.valid_views
        if dtype_ok and prop_ok and view_ok:
            return MUMPS

    return SuperLU


def resolve_solver_class(
    solver_name: str,
    comm: _SubCommunicator | None = None,
) -> type[WFSolver]:
    """Resolves the concrete solver class that will handle matrix solves.

    For ``"auto"``, this returns the solver class that auto-selection
    will pick for the active backend and communicator size. For
    ``"mock"``, this returns the underlying serial solver class that
    ``Mock`` delegates to so callers can inspect its supported views and
    properties.

    Parameters
    ----------
    solver_name : str
        Name of the direct solver or ``"auto"``.
    comm : _SubCommunicator, optional
        Communicator used to determine whether execution is distributed.

    Returns
    -------
    type[WFSolver]
        The resolved solver class.

    """
    if solver_name == "auto":
        if comm is not None and comm.size > 1:
            return _select_distributed_solver_class()
        return _select_non_distributed_solver_class()

    if solver_name == "mock":
        return _select_non_distributed_solver_class()

    if solver_name in _SOLVER_REGISTRY:
        return _SOLVER_REGISTRY[solver_name]

    raise ValueError(f"Unknown direct solver: '{solver_name}'.")


def _select_distributed_solver(
    inputs: dict[str, Any],
    solver_options: dict[str, Any],
) -> WFSolver:
    """Selects and instantiates the best distributed wave function solver."""
    solver_cls = _select_distributed_solver_class()
    if quatrex_comm.rank == 0:
        print(
            f"Auto-selecting {solver_cls.__name__} solver for distributed execution.",
            flush=True,
        )

    if solver_cls is PETSc:
        petsc_options = solver_options.get("petsc_options")
        return PETSc(**inputs, petsc_options=petsc_options)

    return solver_cls(**inputs)


def _select_non_distributed_solver(
    inputs: dict[str, Any],
) -> WFSolver:
    """Selects and instantiates the best serial wave function solver."""
    solver_cls = _select_non_distributed_solver_class(
        matrix_dtype=inputs.get("matrix_dtype"),
        matrix_property=inputs.get("matrix_property"),
        matrix_view=inputs.get("matrix_view"),
    )
    if quatrex_comm.rank == 0:
        print(f"Auto-selecting {solver_cls.__name__} solver.", flush=True)
    return solver_cls(**inputs)


def _auto_select_solver(
    inputs: dict[str, Any],
    solver_options: dict[str, Any],
) -> WFSolver:
    """Auto-selects the best available wave function solver."""
    comm = inputs.get("comm")
    if comm is not None and comm.size > 1:
        return _select_distributed_solver(inputs, solver_options)

    return _select_non_distributed_solver(inputs)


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
        Name of the direct solver: ``"cudss"``, ``"mock"``, ``"mumps"``,
        ``"pardiso"``, ``"petsc"``, ``"superlu"``, ``"thomas"``, or
        ``"auto"``.
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        ``xp.dtype("complex128")``.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is ``"general"``.
    matrix_view : str, optional
        Sparsity view of the system matrix. Default is ``"full"``.
    comm : _SubCommunicator, optional
        Communicator for distributed solves. Must be provided together
        with ``local_rows``.
    local_rows : tuple[int, int], optional
        Exclusive ``(start_row, end_row)`` range owned by this rank.
        Must be provided together with ``comm``.
    solver_options : dict[str, Any], optional
        Additional backend-specific keyword arguments (for example,
        ``{"petsc_options": {...}}`` or ``{"overwrite_b": True}``).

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

    if solver_name not in ("petsc", "auto"):
        opts.pop("petsc_options", None)

    if solver_name in _SOLVER_REGISTRY:
        return _SOLVER_REGISTRY[solver_name](**inputs, **opts)

    if solver_name == "auto":
        return _auto_select_solver(inputs, opts)

    raise ValueError(f"Unknown direct solver: '{solver_name}'.")
