# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes factory and auto-selection helpers for wave function solvers."""

from typing import Any

from qttools import xp
from qttools.comm import comm as quatrex_comm
from qttools.comm.comm import _SubCommunicator
from qttools.wave_function_solver.cudss import cuDSS, cudss_available
from qttools.wave_function_solver.petsc import PETSc, petsc_available
from qttools.wave_function_solver.solver import WFSolver
from qttools.wave_function_solver.superlu import SuperLU
from qttools.wave_function_solver.thomas import Thomas


def _select_distributed_solver(
    inputs: dict[str, Any],
    solver_options: dict[str, Any],
) -> WFSolver:
    """Selects the best wave function solver for distributed execution."""
    if not (cudss_available or petsc_available):
        raise ValueError(
            "Distributed execution requires cuDSS or PETSc to be available."
        )

    if xp.__name__ == "cupy" and cudss_available:
        if quatrex_comm.rank == 0:
            print("Auto-selecting cuDSS solver for distributed execution.", flush=True)
        return cuDSS(**inputs)

    if not petsc_available:
        raise ValueError("Distributed CPU execution requires PETSc to be available.")

    if quatrex_comm.rank == 0:
        print("Auto-selecting PETSc solver for distributed execution.", flush=True)

    petsc_options = solver_options.get("petsc_options")
    return PETSc(**inputs, petsc_options=petsc_options)


def _select_non_distributed_solver(
    inputs: dict[str, Any],
) -> WFSolver:
    """Selects the best wave function solver for non-distributed execution."""
    if xp.__name__ == "cupy" and cudss_available:
        if quatrex_comm.rank == 0:
            print("Auto-selecting cuDSS solver.", flush=True)
        return cuDSS(**inputs)

    if quatrex_comm.rank == 0:
        print("Auto-selecting SuperLU solver as fallback.", flush=True)
    return SuperLU(**inputs)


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
        Name of the direct solver: ``"cudss"``, ``"petsc"``,
        ``"superlu"``, ``"thomas"``, or ``"auto"``.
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

    solvers: dict[str, type[WFSolver]] = {
        "cudss": cuDSS,
        "petsc": PETSc,
        "superlu": SuperLU,
        "thomas": Thomas,
    }

    if solver_name in solvers:
        return solvers[solver_name](**inputs, **opts)

    if solver_name == "auto":
        return _auto_select_solver(inputs, opts)

    raise ValueError(f"Unknown direct solver: '{solver_name}'.")
