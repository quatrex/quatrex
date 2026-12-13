# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import importlib.util
from dataclasses import dataclass, field

import pytest

from qttools import xp
from qttools.wave_function_solver import (
    MUMPS,
    PARDISO,
    Mock,
    PETSc,
    SuperLU,
    Thomas,
    WFSolver,
    cuDSS,
)

NUM_ROWS = [
    pytest.param(27, id="27-rows"),
    pytest.param(53, id="53-rows"),
]
NUM_RHS = [
    pytest.param(1, id="1-rhs"),
    pytest.param(12, id="12-rhs"),
]


@pytest.fixture(params=NUM_ROWS)
def n(request: pytest.FixtureRequest) -> int:
    """Fixture to provide the number of rows for the sparse matrix."""
    return request.param


@pytest.fixture(params=NUM_RHS)
def m(request: pytest.FixtureRequest) -> int:
    """Fixture to provide the number of right-hand sides for the solver."""
    return request.param


mumps_available = importlib.util.find_spec("mumps") is not None
nvmath_available = importlib.util.find_spec("nvmath") is not None
pardiso_available = importlib.util.find_spec("pydiso") is not None
petsc_available = importlib.util.find_spec("petsc4py") is not None


@dataclass(frozen=True)
class WFSolverSpec:
    solver_type: type[WFSolver]
    order: str = "C"
    solver_options: dict[str, object] = field(default_factory=dict)
    use_banded: bool = False
    supports_symmetric_upper: bool = False
    supports_hermitian_upper: bool = False


SOLVER_SPECS = [
    pytest.param(
        WFSolverSpec(
            solver_type=SuperLU,
        ),
        id="superlu",
    ),
    pytest.param(
        WFSolverSpec(
            solver_type=MUMPS,
        ),
        id="mumps",
        marks=[
            pytest.mark.skipif(
                not mumps_available, reason="Requires python-mumps package"
            ),
            pytest.mark.skipif(xp.__name__ != "numpy", reason="Requires numpy backend"),
        ],
    ),
    pytest.param(
        WFSolverSpec(
            solver_type=PARDISO,
            supports_symmetric_upper=True,
            supports_hermitian_upper=True,
        ),
        id="pardiso",
        marks=[
            pytest.mark.skipif(not pardiso_available, reason="Requires pydiso package"),
            pytest.mark.skipif(xp.__name__ != "numpy", reason="Requires numpy backend"),
        ],
    ),
    pytest.param(
        WFSolverSpec(
            solver_type=cuDSS,
            order="F",
            supports_symmetric_upper=True,
            supports_hermitian_upper=True,
        ),
        id="cudss",
        marks=[
            pytest.mark.skipif(
                not nvmath_available, reason="Requires nvmath-python package"
            ),
            pytest.mark.skipif(xp.__name__ != "cupy", reason="Requires cupy backend"),
        ],
    ),
    pytest.param(
        WFSolverSpec(
            solver_type=Mock,
            order="F",
            supports_symmetric_upper=(
                (xp.__name__ == "cupy" and nvmath_available)
                or (xp.__name__ == "numpy" and pardiso_available)
            ),
            supports_hermitian_upper=(
                (xp.__name__ == "cupy" and nvmath_available)
                or (xp.__name__ == "numpy" and pardiso_available)
            ),
        ),
        id="mock",
    ),
    pytest.param(
        WFSolverSpec(
            solver_type=PETSc,
            order="F",
            solver_options={
                "petsc_options": {
                    "ksp_type": "preonly",
                    "pc_type": "lu",
                    "pc_factor_mat_solver_type": "superlu_dist",
                }
            },
            # NOTE: Not the most comprehensive test for PETSc, since it
            # can handle real *or* complex matrices, just not both
            # within the same build.
            supports_symmetric_upper=False,
            # NOTE: superlu_dist does not support Hermitian matrices, so
            # we cannot test for that here.
            supports_hermitian_upper=False,
        ),
        id="petsc",
        marks=[
            pytest.mark.skipif(not petsc_available, reason="Requires petsc4py package")
        ],
    ),
    pytest.param(
        WFSolverSpec(
            solver_type=Thomas,
            use_banded=True,
            supports_symmetric_upper=True,
            supports_hermitian_upper=True,
        ),
        id="thomas",
    ),
]


@pytest.fixture(params=SOLVER_SPECS)
def solver_spec(request: pytest.FixtureRequest) -> WFSolverSpec:
    return request.param
