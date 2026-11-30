# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import pytest
from mpi4py.MPI import COMM_WORLD as comm

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.utils.mpi_utils import get_section_sizes
from qttools.wave_function_solver import (
    SolverState,
    SuperLU,
    Thomas,
    configure_solver,
    cuDSS,
)

from .conftest import WFSolverSpec, nvmath_available


def _assemble_banded_matrix(n: int, format: str) -> sparse.spmatrix:
    """Assembles a random diagonally dominant banded matrix."""
    # NOTE: Important that the number of diagonals is not too small,
    # otherwise the absence of pivoting in the Thomas algorithm will
    # lead to large errors.
    num_diags = max(n // 2, 1)
    offsets = xp.arange(-num_diags // 2, num_diags // 2)

    a = sparse.diags(
        xp.exp(-5 * xp.abs(offsets)),
        offsets=offsets,
        shape=(n, n),
        format=format,
    )
    a.data = a.data * (
        xp.random.rand(*a.data.shape) + 1j * xp.random.rand(*a.data.shape)
    )
    a.setdiag(xp.abs(a.diagonal() * 10))
    return a


def _assemble_system(
    n: int,
    m: int,
    sparse_format: str,
    order: str = "C",
    use_banded: bool = False,
) -> tuple[sparse.spmatrix, NDArray]:
    """Assembles a random complex sparse linear system."""
    if use_banded:
        a = _assemble_banded_matrix(n, sparse_format)
    else:
        a = sparse.random(n, n, density=0.1, format=sparse_format, dtype=float)
        a += 1j * sparse.random(n, n, density=0.1, format=sparse_format, dtype=float)
        a += sparse.diags([2.0] * n, format=sparse_format, dtype=float)

    b = xp.random.rand(n, m) + 1j * xp.random.rand(n, m)
    b = xp.asarray(b, order=order)
    return a, b


def test_solve(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests explicit analyze -> factorize -> solve."""
    a, b = _assemble_system(
        n,
        m,
        sparse_format=solver_spec.solver_type.preferred_format,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    with solver_spec.solver_type(**solver_spec.solver_options) as solver:
        solver.analyze(a)
        solver.factorize(a)
        x = solver.solve(b)

    assert x.shape == (n, m)
    assert xp.allclose(a @ x, b, atol=1e-6)


def test_solve_1d_rhs(n: int, solver_spec: WFSolverSpec):
    """Tests that a 1D right-hand side returns a 1D solution."""
    a, b_2d = _assemble_system(
        n,
        1,
        sparse_format=solver_spec.solver_type.preferred_format,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    b = b_2d[:, 0]

    with solver_spec.solver_type(**solver_spec.solver_options) as solver:
        solver.analyze(a)
        solver.factorize(a)
        x = solver.solve(b)

    assert x.shape == (n,)
    assert xp.allclose(a @ x, b, atol=1e-6)


def test_reuse_analysis(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests reusing symbolic analysis across factorize() calls."""
    a, b1 = _assemble_system(
        n,
        m,
        sparse_format=solver_spec.solver_type.preferred_format,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    with solver_spec.solver_type(**solver_spec.solver_options) as solver:
        solver.analyze(a)
        solver.factorize(a)
        x1 = solver.solve(b1)
        assert xp.allclose(a @ x1, b1, atol=1e-6)

        # Modify values in-place (preserving indptr/indices buffers) and re-factorize.
        a.data[:] *= 10
        __, b2 = _assemble_system(
            n,
            2 * m,
            sparse_format=solver_spec.solver_type.preferred_format,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )
        solver.factorize(a)
        x2 = solver.solve(b2)
        assert x2.shape == (n, 2 * m)
        assert xp.allclose(a @ x2, b2, atol=1e-6)


def test_reuse_factorization(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests reusing numerical factorization across multiple solve() calls."""
    a, b1 = _assemble_system(
        n,
        m,
        sparse_format=solver_spec.solver_type.preferred_format,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    with solver_spec.solver_type(**solver_spec.solver_options) as solver:
        solver.analyze(a)
        solver.factorize(a)
        x1 = solver.solve(b1)
        assert xp.allclose(a @ x1, b1, atol=1e-6)

        __, b2 = _assemble_system(
            n,
            2 * m,
            sparse_format=solver_spec.solver_type.preferred_format,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )
        x2 = solver.solve(b2)
        assert x2.shape == (n, 2 * m)
        assert xp.allclose(a @ x2, b2, atol=1e-6)


def test_solver_state_transitions(solver_spec: WFSolverSpec):
    """Tests strict state transitions and out-of-order error handling."""
    a, b = _assemble_system(
        27,
        2,
        sparse_format=solver_spec.solver_type.preferred_format,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    with solver_spec.solver_type(**solver_spec.solver_options) as solver:
        assert solver.state is SolverState.UNINITIALIZED
        assert not solver.is_analyzed
        assert not solver.is_factorized

        with pytest.raises(RuntimeError, match="analyzed"):
            solver.factorize(a)
        with pytest.raises(RuntimeError, match="factorized"):
            solver.solve(b)

        solver.analyze(a)
        assert solver.state is SolverState.ANALYZED
        assert solver.is_analyzed
        assert not solver.is_factorized

        with pytest.raises(RuntimeError, match="factorized"):
            solver.solve(b)

        solver.factorize(a)
        assert solver.state is SolverState.FACTORIZED
        assert solver.is_analyzed
        assert solver.is_factorized

        x = solver.solve(b)
        assert xp.allclose(a @ x, b, atol=1e-6)

        # Re-analyzing invalidates prior factorization.
        solver.analyze(a)
        assert solver.state is SolverState.ANALYZED
        assert not solver.is_factorized
        with pytest.raises(RuntimeError, match="factorized"):
            solver.solve(b)

        solver.reset()
        assert solver.state is SolverState.UNINITIALIZED
        assert not solver.is_analyzed
        assert not solver.is_factorized


def test_real_symmetric_system(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests solving a real symmetric system with upper-triangular view."""
    if not solver_spec.supports_symmetric_upper:
        pytest.skip(
            f"{solver_spec.solver_type.__name__} does not support symmetric upper-view systems."
        )

    fmt = solver_spec.solver_type.preferred_format
    a, b = _assemble_system(
        n,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    a = a.real.astype(xp.float64)
    a = a + a.T
    b = b.real.astype(xp.float64, order=solver_spec.order)
    a_upper = sparse.triu(a, format=fmt)

    with solver_spec.solver_type(
        matrix_dtype=xp.float64,
        matrix_property="symmetric_indefinite",
        matrix_view="upper",
        **solver_spec.solver_options,
    ) as solver:
        solver.analyze(a_upper)
        solver.factorize(a_upper)
        x = solver.solve(b)

    assert x.shape == (n, m)
    assert xp.allclose(a @ x, b, atol=1e-6)


def test_complex_hermitian_system(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests solving a complex Hermitian system with upper-triangular view."""
    if not solver_spec.supports_hermitian_upper:
        pytest.skip(
            f"{solver_spec.solver_type.__name__} does not support Hermitian upper-view systems."
        )

    fmt = solver_spec.solver_type.preferred_format
    a, b = _assemble_system(
        n,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    a = a.conj().T + a
    a_upper = sparse.triu(a, format=fmt)

    with solver_spec.solver_type(
        matrix_dtype=xp.complex128,
        matrix_property="hermitian_indefinite",
        matrix_view="upper",
        **solver_spec.solver_options,
    ) as solver:
        solver.analyze(a_upper)
        solver.factorize(a_upper)
        x = solver.solve(b)

    assert x.shape == (n, m)
    assert xp.allclose(a @ x, b, atol=1e-6)


def test_invalid_matrix_metadata():
    """Tests validation of matrix_dtype, matrix_property, and matrix_view."""
    with pytest.raises(ValueError, match="Invalid matrix dtype"):
        SuperLU(matrix_dtype=xp.int32)

    with pytest.raises(ValueError, match="Invalid matrix property"):
        SuperLU(matrix_property="not_a_property")

    with pytest.raises(ValueError, match="Invalid matrix view"):
        SuperLU(matrix_view="not_a_view")

    with pytest.raises(ValueError, match="not compatible"):
        Thomas(matrix_property="general", matrix_view="upper")

    with pytest.raises(ValueError, match="requires a complex"):
        Thomas(
            matrix_dtype=xp.float64,
            matrix_property="hermitian_indefinite",
            matrix_view="upper",
        )

    with pytest.raises(ValueError, match="not supported"):
        SuperLU(
            matrix_dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        )

    # Mismatched matrix/RHS dtype at runtime.
    a, b = _assemble_system(16, 2, sparse_format="csc")
    solver = SuperLU(matrix_dtype=xp.float64)
    with pytest.raises(ValueError, match="matrix_dtype"):
        solver.analyze(a)

    solver_c = SuperLU(matrix_dtype=xp.complex128)
    solver_c.analyze(a)
    solver_c.factorize(a)
    with pytest.raises(ValueError, match="matrix_dtype"):
        solver_c.solve(b.real.astype(xp.float64))


@pytest.mark.skipif(not nvmath_available, reason="Requires nvmath-python package")
@pytest.mark.skipif(xp.__name__ != "cupy", reason="Requires cupy backend")
def test_cudss_indptr_indices_constancy():
    """Tests that cuDSS enforces constant indptr/indices across factorize()."""
    a, b = _assemble_system(27, 3, sparse_format="csr", order="F")
    a_copy = a.copy()

    with cuDSS() as solver:
        solver.analyze(a)
        solver.factorize(a)
        x1 = solver.solve(b)
        assert xp.allclose(a @ x1, b, atol=1e-6)

        # New indptr/indices buffers without re-analyzing must fail.
        with pytest.raises(ValueError, match="indptr"):
            solver.factorize(a_copy)

        # Re-analyzing with the new matrix succeeds.
        solver.analyze(a_copy)
        solver.factorize(a_copy)
        x2 = solver.solve(b)
        assert xp.allclose(a_copy @ x2, b, atol=1e-6)


def test_configure_solver():
    """Tests the configure_solver factory helper."""
    s_superlu = configure_solver("superlu")
    assert isinstance(s_superlu, SuperLU)

    s_thomas = configure_solver(
        "thomas",
        matrix_dtype=xp.float64,
        matrix_property="symmetric_indefinite",
        matrix_view="upper",
        solver_options={"overwrite_b": True},
    )
    assert isinstance(s_thomas, Thomas)

    s_auto = configure_solver("auto")
    if xp.__name__ == "cupy" and nvmath_available:
        assert isinstance(s_auto, cuDSS)
        s_auto.close()
    else:
        assert isinstance(s_auto, SuperLU)

    with pytest.raises(ValueError, match="Unknown direct solver"):
        configure_solver("nonexistent")


@pytest.mark.mpi(min_size=2)
def test_distributed_solve(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests the wave function solver in a distributed setting."""
    if not solver_spec.solver_type.supports_distributed:
        pytest.skip(
            f"{solver_spec.solver_type.__name__} does not support distributed solving."
        )

    fmt = solver_spec.solver_type.preferred_format
    a, b = None, None
    if comm.rank == 0:
        a, b = _assemble_system(
            n,
            m,
            sparse_format=fmt,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )

    a = comm.bcast(a, root=0)
    b = comm.bcast(b, root=0)

    section_sizes, __ = get_section_sizes(n, comm.size)
    section_offsets = [sum(section_sizes[:i]) for i in range(comm.size + 1)]
    local_rows = (section_offsets[comm.rank], section_offsets[comm.rank + 1])

    a_local = a[local_rows[0] : local_rows[1], :]
    b_local = xp.require(
        b[local_rows[0] : local_rows[1], :],
        requirements=solver_spec.order,
    )

    with solver_spec.solver_type(
        comm=_SubCommunicator(comm, {}),
        local_rows=local_rows,
        **solver_spec.solver_options,
    ) as solver:
        solver.analyze(a_local)
        solver.factorize(a_local)
        x_local = solver.solve(b_local)

    x = xp.concatenate(comm.allgather(x_local), axis=0)
    assert x.shape == (n, m)
    assert xp.allclose(a @ x, b, atol=1e-6)


@pytest.mark.mpi(min_size=2)
def test_distributed_real_symmetric_system(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests solving a distributed real symmetric system with upper view."""
    if not solver_spec.solver_type.supports_distributed:
        pytest.skip(
            f"{solver_spec.solver_type.__name__} does not support distributed solving."
        )
    if not solver_spec.supports_symmetric_upper:
        pytest.skip(
            f"{solver_spec.solver_type.__name__} does not support symmetric upper-view systems."
        )

    fmt = solver_spec.solver_type.preferred_format
    a, b = None, None
    if comm.rank == 0:
        a, b = _assemble_system(
            n,
            m,
            sparse_format=fmt,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )
        a = a.real.astype(xp.float64)
        a = a + a.T
        b = b.real.astype(xp.float64, order=solver_spec.order)

    a = comm.bcast(a, root=0)
    b = comm.bcast(b, root=0)

    section_sizes, __ = get_section_sizes(n, comm.size)
    section_offsets = [sum(section_sizes[:i]) for i in range(comm.size + 1)]
    local_rows = (section_offsets[comm.rank], section_offsets[comm.rank + 1])

    a_local = sparse.triu(a, format=fmt)[local_rows[0] : local_rows[1], :]
    b_local = xp.require(
        b[local_rows[0] : local_rows[1], :],
        requirements=solver_spec.order,
    )

    with solver_spec.solver_type(
        matrix_dtype=xp.float64,
        matrix_property="symmetric_indefinite",
        matrix_view="upper",
        comm=_SubCommunicator(comm, {}),
        local_rows=local_rows,
        **solver_spec.solver_options,
    ) as solver:
        solver.analyze(a_local)
        solver.factorize(a_local)
        x_local = solver.solve(b_local)

    x = xp.concatenate(comm.allgather(x_local), axis=0)
    assert x.shape == (n, m)
    assert xp.allclose(a @ x, b, atol=1e-6)
