# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import pytest

from qttools import xp
from qttools.boundary_conditions.boundary_system import BaseBoundarySystem
from qttools.comm import comm


@pytest.fixture(autouse=True, scope="module")
def _configure_comm():
    """Configures the communicator for the memoization agreement check."""
    backend = "device_mpi"
    config = {
        "all_to_all": backend,
        "all_gather": backend,
        "all_reduce": backend,
        "bcast": backend,
        "send_recv": backend,
    }
    comm.configure(
        block_comm_size=1,
        block_comm_config=config,
        stack_comm_config=config,
        override=True,
    )


class DummyBoundarySystem(BaseBoundarySystem):
    """Boundary system with scripted residuals and a counting solver."""

    def __init__(self, rel_residuals, abs_residuals, **kwargs):
        self.rel_residuals = xp.asarray(rel_residuals, dtype=xp.float64)
        self.abs_residuals = xp.asarray(abs_residuals, dtype=xp.float64)
        self.solve_calls = 0
        super().__init__(self._boundary_solver, **kwargs)

    def _boundary_solver(self, boundary_system, contact, **kwargs):
        self.solve_calls += 1
        return xp.full((2, 2), float(self.solve_calls), dtype=xp.float64)

    def _fixed_point_step(self, boundary_system, solution):
        return solution

    def _get_starting_guess(self, boundary_system):
        return xp.zeros((2, 2), dtype=xp.float64)

    def _get_residuals(self, boundary_system, test_solution):
        return self.rel_residuals, self.abs_residuals, test_solution


def _second_solve_recomputes(system: DummyBoundarySystem) -> bool:
    """Solves twice and reports whether the second call called the solver."""
    boundary_system = (None, None, None)
    system._memoized_solve(boundary_system, "contact")
    calls_after_first = system.solve_calls
    assert calls_after_first == 1
    system._memoized_solve(boundary_system, "contact")
    return system.solve_calls > calls_after_first


def test_converged_cache_is_reused():
    """A converged cached solution is reused instead of recomputed."""
    system = DummyBoundarySystem(
        rel_residuals=[0.0],
        abs_residuals=[0.0],
        memoization_mode="auto",
        agreement_threshold=0.999,
    )
    assert not _second_solve_recomputes(system)


def test_diverged_cache_is_recomputed():
    """A cached solution that no longer converges is recomputed."""
    system = DummyBoundarySystem(
        rel_residuals=[1.0],
        abs_residuals=[1.0],
        memoization_mode="auto",
        agreement_threshold=0.999,
    )
    assert _second_solve_recomputes(system)


def test_agreement_is_fraction_of_systems():
    """Agreement is normalized per system, also when a rank has several."""
    system = DummyBoundarySystem(
        rel_residuals=[0.0, 0.0, 0.0],
        abs_residuals=[0.0, 0.0, 0.0],
        memoization_mode="auto",
        agreement_threshold=0.999,
    )
    assert not _second_solve_recomputes(system)


@pytest.mark.parametrize(
    "converged, recomputes",
    [
        ([True, True, False], False),
        ([True, False, False], True),
    ],
)
def test_agreement_fraction_against_threshold(converged, recomputes):
    """The agreement fraction is compared with the threshold."""
    residuals = [0.0 if flag else 1.0 for flag in converged]
    system = DummyBoundarySystem(
        rel_residuals=residuals,
        abs_residuals=residuals,
        memoization_mode="auto",
        agreement_threshold=0.5,
    )
    assert _second_solve_recomputes(system) is recomputes
