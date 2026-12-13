# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import os

import pytest
from mpi4py.MPI import COMM_WORLD as comm

import qttools.wave_function_solver.configure as configure_module
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.utils.mpi_utils import get_section_sizes
from qttools.wave_function_solver import (
    MATRIX_DTYPES,
    MATRIX_PROPERTIES,
    MATRIX_VIEWS,
    Mock,
    PETSc,
    SolverState,
    SuperLU,
    Thomas,
    configure_solver,
    cuDSS,
    resolve_solver_class,
)

from .conftest import WFSolverSpec, nvmath_available, petsc_available


def _assemble_banded_matrix(
    n: int, format: str, dtype: xp.dtype = xp.dtype("complex128")
) -> sparse.spmatrix:
    """Assembles a random diagonally dominant banded matrix.

    Parameters
    ----------
    n : int
        Number of rows/columns in the square matrix.
    format : str
        The format of the sparse matrix (e.g., `'csr'`, `'csc'`,
        `'coo'`).
    dtype : xp.dtype, optional
        The data type of the generated matrix. Default is
        `xp.dtype("complex128")`.

    Returns
    -------
    a : sparse.spmatrix
        The generated sparse banded system matrix in the specified
        format.

    """
    # NOTE: Important that the number of diagonals is not too small,
    # otherwise the absence of pivoting in the Thomas algorithm will
    # lead to large errors.
    num_diags = max(n // 2, 1)
    offsets = xp.arange(-num_diags // 2, num_diags // 2)

    a = sparse.diags(
        # This roughly mimics the decay of off-diagonal elements in a
        # Hamiltonian matrix.
        xp.exp(-5 * xp.abs(offsets)),
        offsets=offsets,
        shape=(n, n),
        format=format,
    )
    is_complex = xp.issubdtype(dtype, xp.complexfloating)
    rng = xp.random.default_rng(seed=42)
    if is_complex:
        scale = rng.random(a.data.shape) + 1j * rng.random(a.data.shape)
    else:
        scale = rng.random(a.data.shape)
    a = a.astype(dtype)
    a.data = (a.data * scale).astype(dtype)

    # Make the matrix strongly diagonally dominant.
    a.setdiag(xp.abs(a.diagonal() * 10).astype(dtype))
    return a.asformat(format)


def _assemble_system(
    n: int,
    m: int,
    sparse_format: str,
    order: str = "C",
    use_banded: bool = False,
    dtype: xp.dtype = xp.dtype("complex128"),
    matrix_property: str = "general",
    matrix_view: str = "full",
) -> tuple[sparse.spmatrix, sparse.spmatrix, NDArray]:
    """Assembles a random sparse system of equations.

    Parameters
    ----------
    n : int
        Number of rows/columns in the square matrix.
    m : int
        Number of columns in the right-hand side matrix.
    sparse_format : str
        The format of the sparse matrix (e.g., `'csc'`, `'csr'`,
        `'coo'`).
    order : str, optional
        The memory order of the right-hand side matrix, `'C'` for
        row-major or `'F'` for column-major. Default is `'C'`.
    use_banded : bool, optional
        Whether to assemble a banded matrix instead of a general sparse
        matrix. Default is `False`. If `True`, the matrix will have a
        bandwidth of approximately `n // 2`, which is suitable for
        testing the Thomas solver. If `False`, a general sparse matrix
        with random sparsity pattern will be generated, which is better
        for testing the other solvers.
    dtype : xp.dtype, optional
        The data type of the system matrix and right-hand side. Default
        is `xp.dtype("complex128")`.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is `"general"`.
    matrix_view : str, optional
        Sparsity view to extract (`"full"`, `"upper"`, or `"lower"`).
        Default is `"full"`.

    Returns
    -------
    a : sparse.spmatrix
        The full generated sparse system matrix in the specified format.
    a_view : sparse.spmatrix
        The requested view of the system matrix (`a`, `triu(a)`, or
        `tril(a)`).
    b : NDArray
        The right-hand side matrix with shape `(n, m)`.

    """
    dtype = xp.dtype(dtype)
    is_complex = xp.issubdtype(dtype, xp.complexfloating)

    if use_banded:
        a = _assemble_banded_matrix(n, sparse_format, dtype=dtype)
    else:
        rng = xp.random.RandomState(seed=42)
        a = sparse.random(
            n, n, density=0.1, format=sparse_format, dtype=float, random_state=rng
        )
        if is_complex:
            a = a + 1j * sparse.random(
                n, n, density=0.1, format=sparse_format, dtype=float, random_state=rng
            )
        a = a + sparse.diags([2.0] * n, format=sparse_format, dtype=float)
        a = a.astype(dtype).asformat(sparse_format)

    if matrix_property in ("symmetric_indefinite", "symmetric_positive_definite"):
        a = (a + a.T).asformat(sparse_format)
    elif matrix_property in ("hermitian_indefinite", "hermitian_positive_definite"):
        a = (a + a.conj().T).asformat(sparse_format)

    if matrix_property in (
        "symmetric_positive_definite",
        "hermitian_positive_definite",
    ):
        # Make strictly diagonally dominant with positive real diagonal
        # -> SPD/HPD.
        row_sums = xp.asarray(abs(a).sum(axis=1)).ravel()
        a.setdiag((row_sums + 2.0).astype(dtype))
        a = a.asformat(sparse_format)

    if matrix_view == "upper":
        a_view = sparse.triu(a, format=sparse_format)
    elif matrix_view == "lower":
        a_view = sparse.tril(a, format=sparse_format)
    else:
        a_view = a

    rng = xp.random.default_rng(seed=42)
    if is_complex:
        b = (rng.random((n, m)) + 1j * rng.random((n, m))).astype(dtype)
    else:
        b = rng.random((n, m)).astype(dtype)
    b = xp.asarray(b, order=order)
    return a, a_view, b


def _tolerance_for_dtype(dtype: xp.dtype) -> float:
    """Returns residual tolerance appropriate for single or double
    precision."""
    if xp.dtype(dtype) in (xp.dtype("float32"), xp.dtype("complex64")):
        return 1e-3
    return 1e-6


def _effective_solver_class(solver_type):
    """Returns the underlying solver class for capability checks."""
    if solver_type is Mock:
        return resolve_solver_class("mock")
    return solver_type


def test_solve(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests explicit analyze -> factorize -> solve."""
    a, _, b = _assemble_system(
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
    a, _, b_2d = _assemble_system(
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


VALID_MATRIX_COMBINATIONS = [
    pytest.param(
        (dtype, prop, view),
        id=f"{dtype.name}-{prop}-{view}",
    )
    for dtype in MATRIX_DTYPES
    for prop in MATRIX_PROPERTIES
    for view in MATRIX_VIEWS
    if not (view != "full" and prop == "general")
    and not (
        prop.startswith("hermitian") and not xp.issubdtype(dtype, xp.complexfloating)
    )
    and not (
        prop == "symmetric_positive_definite"
        and xp.issubdtype(dtype, xp.complexfloating)
    )
]


@pytest.mark.parametrize("matrix_combo", VALID_MATRIX_COMBINATIONS)
def test_matrix_combinations(matrix_combo, solver_spec: WFSolverSpec):
    """Tests all valid (matrix_dtype, matrix_property, matrix_view)
    combinations."""
    dtype, prop, view = matrix_combo
    eff_cls = _effective_solver_class(solver_spec.solver_type)

    if dtype not in eff_cls.valid_dtypes:
        pytest.skip(f"{eff_cls.__name__} does not support dtype {dtype}.")
    if prop not in eff_cls.valid_properties:
        pytest.skip(f"{eff_cls.__name__} does not support property {prop}.")
    if view not in eff_cls.valid_views:
        pytest.skip(f"{eff_cls.__name__} does not support view {view}.")

    # Backend-specific restrictions.
    if eff_cls is Thomas:
        if prop.startswith("symmetric") and xp.issubdtype(dtype, xp.complexfloating):
            pytest.skip("Thomas does not support complex non-Hermitian symmetric.")
        if prop != "general" and view != "upper":
            pytest.skip("Thomas requires 'upper' view for symmetric/Hermitian.")
    if eff_cls.__name__ == "PARDISO" and prop != "general" and view != "upper":
        pytest.skip("PARDISO requires 'upper' view for symmetric/Hermitian.")
    if eff_cls is PETSc and petsc_available:
        from petsc4py import PETSc as petsc

        if dtype != petsc.ScalarType:
            pytest.skip(f"PETSc compiled with ScalarType={petsc.ScalarType}.")
        if prop != "general":
            pytest.skip("PETSc superlu_dist test only validates general matrices.")

    n, m = 27, 4
    fmt = solver_spec.solver_type.preferred_format
    a_full, a_view, b = _assemble_system(
        n,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
        dtype=dtype,
        matrix_property=prop,
        matrix_view=view,
    )

    with solver_spec.solver_type(
        matrix_dtype=dtype,
        matrix_property=prop,
        matrix_view=view,
        **solver_spec.solver_options,
    ) as solver:
        solver.analyze(a_view)
        solver.factorize(a_view)
        x = solver.solve(b)

    tol = _tolerance_for_dtype(dtype)
    assert x.shape == (n, m)
    assert x.dtype == dtype
    assert xp.allclose(a_full @ x, b, atol=tol, rtol=tol)


def test_solve_same_system_repeatedly(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests solving the same system repeatedly (reusing factorization
    and analysis)."""
    fmt = solver_spec.solver_type.preferred_format
    a, _, b1 = _assemble_system(
        n,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    _, _, b2 = _assemble_system(
        n,
        2 * m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    _, _, b3 = _assemble_system(
        n,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )

    with solver_spec.solver_type(**solver_spec.solver_options) as solver:
        solver.analyze(a)
        solver.factorize(a)

        # Solve twice with the same factorization.
        x1 = solver.solve(b1)
        assert x1.shape == (n, m)
        assert xp.allclose(a @ x1, b1, atol=1e-6)

        x2 = solver.solve(b2)
        assert x2.shape == (n, 2 * m)
        assert xp.allclose(a @ x2, b2, atol=1e-6)

        # Re-factorize the exact same system without re-analyzing.
        solver.factorize(a)
        x3 = solver.solve(b3)
        assert x3.shape == (n, m)
        assert xp.allclose(a @ x3, b3, atol=1e-6)

        # Modify values in-place (preserving indptr/indices buffers) and
        # re-factorize.
        a.data[:] *= 10
        solver.factorize(a)
        x4 = solver.solve(b2)
        assert x4.shape == (n, 2 * m)
        assert xp.allclose(a @ x4, b2, atol=1e-6)


def test_solve_different_systems_sequentially(
    n: int, m: int, solver_spec: WFSolverSpec
):
    """Tests solving two different systems (new sparsity and new size)
    sequentially."""
    fmt = solver_spec.solver_type.preferred_format
    a1, _, b1 = _assemble_system(
        n,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    a2, _, b2 = _assemble_system(
        n,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )
    n2 = n + 10
    a3, _, b3 = _assemble_system(
        n2,
        m,
        sparse_format=fmt,
        order=solver_spec.order,
        use_banded=solver_spec.use_banded,
    )

    with solver_spec.solver_type(**solver_spec.solver_options) as solver:
        # First system.
        solver.analyze(a1)
        solver.factorize(a1)
        x1 = solver.solve(b1)
        assert x1.shape == (n, m)
        assert xp.allclose(a1 @ x1, b1, atol=1e-6)

        # Second system: same size, different sparsity pattern and
        # values.
        solver.analyze(a2)
        solver.factorize(a2)
        x2 = solver.solve(b2)
        assert x2.shape == (n, m)
        assert xp.allclose(a2 @ x2, b2, atol=1e-6)

        # Third system: different size and sparsity pattern.
        solver.analyze(a3)
        solver.factorize(a3)
        x3 = solver.solve(b3)
        assert x3.shape == (n2, m)
        assert xp.allclose(a3 @ x3, b3, atol=1e-6)


def test_solver_state_transitions(solver_spec: WFSolverSpec):
    """Tests strict state transitions and out-of-order error
    handling."""
    a, _, b = _assemble_system(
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


def test_invalid_matrix_metadata():
    """Tests validation of matrix_dtype, matrix_property, and
    matrix_view."""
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

    with pytest.raises(ValueError, match="requires a real"):
        SuperLU(
            matrix_dtype=xp.complex128,
            matrix_property="symmetric_positive_definite",
            matrix_view="full",
        )

    with pytest.raises(ValueError, match="not supported"):
        SuperLU(
            matrix_dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        )

    # Mismatched matrix/RHS dtype at runtime.
    a, _, b = _assemble_system(16, 2, sparse_format="csc")
    solver = SuperLU(matrix_dtype=xp.float64)
    with pytest.raises(ValueError, match="matrix_dtype"):
        solver.analyze(a)

    solver_c = SuperLU(matrix_dtype=xp.complex128)
    solver_c.analyze(a)
    solver_c.factorize(a)
    with pytest.raises(ValueError, match="matrix_dtype"):
        solver_c.solve(b.real.astype(xp.float64))
    solver_c.close()


@pytest.mark.skipif(not nvmath_available, reason="Requires nvmath-python package")
@pytest.mark.skipif(xp.__name__ != "cupy", reason="Requires cupy backend")
def test_cudss_indptr_indices_constancy():
    """Tests that cuDSS enforces constant indptr/indices across
    factorize()."""
    a, _, b = _assemble_system(27, 3, sparse_format="csr", order="F")
    a_copy = a.copy()

    with cuDSS() as solver:
        solver.analyze(a)
        solver.factorize(a)
        x1 = solver.solve(b)
        assert xp.allclose(a @ x1, b, atol=1e-6)

        # New indptr/indices buffers without re-analyzing must fail and
        # drop FACTORIZED state.
        with pytest.raises(ValueError, match="indptr"):
            solver.factorize(a_copy)
        assert solver.state is SolverState.ANALYZED

        # Re-analyzing with the new matrix succeeds.
        solver.analyze(a_copy)
        solver.factorize(a_copy)
        x2 = solver.solve(b)
        assert xp.allclose(a_copy @ x2, b, atol=1e-6)


def test_configure_solver(monkeypatch):
    """Tests the configure_solver factory and resolve_solver_class
    helpers."""
    s_superlu = configure_solver("superlu")
    assert isinstance(s_superlu, SuperLU)
    assert resolve_solver_class("superlu") is SuperLU
    s_superlu.close()

    s_thomas = configure_solver(
        "thomas",
        matrix_dtype=xp.float64,
        matrix_property="symmetric_indefinite",
        matrix_view="upper",
        solver_options={"overwrite_b": True},
    )
    assert isinstance(s_thomas, Thomas)
    s_thomas.close()

    with pytest.warns(UserWarning, match="Mock"):
        s_mock = configure_solver("mock")
    assert isinstance(s_mock, Mock)
    s_mock.close()

    # Default auto selection.
    s_auto = configure_solver("auto")
    expected_auto_cls = resolve_solver_class("auto")
    assert isinstance(s_auto, expected_auto_cls)
    s_auto.close()

    # Auto selection with real dtype agrees with resolve_solver_class.
    expected_real_cls = resolve_solver_class("auto", matrix_dtype=xp.float64)
    s_auto_real = configure_solver("auto", matrix_dtype=xp.float64)
    assert isinstance(s_auto_real, expected_real_cls)
    s_auto_real.close()

    # Auto selection with float32 falls back to a solver supporting float32.
    expected_f32_cls = resolve_solver_class("auto", matrix_dtype=xp.float32)
    s_auto_f32 = configure_solver("auto", matrix_dtype=xp.float32)
    assert isinstance(s_auto_f32, expected_f32_cls)
    assert xp.dtype("float32") in expected_f32_cls.valid_dtypes
    s_auto_f32.close()

    # Auto selection with upper view: succeeds when an upper-view solver is
    # available, otherwise raises a clear ValueError from both helpers.
    has_upper_solver = (xp.__name__ == "cupy" and configure_module.cudss_available) or (
        xp.__name__ == "numpy" and configure_module.pardiso_available
    )
    if has_upper_solver:
        expected_upper_cls = resolve_solver_class(
            "auto",
            matrix_dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        )
        s_auto_upper = configure_solver(
            "auto",
            matrix_dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        )
        assert isinstance(s_auto_upper, expected_upper_cls)
        assert "upper" in expected_upper_cls.valid_views
        s_auto_upper.close()

    # solver_options are forwarded in "auto" (except petsc_options for
    # non-PETSc solvers).
    s_auto_petsc_opt = configure_solver(
        "auto",
        solver_options={"petsc_options": {"ksp_type": "preonly"}},
    )
    s_auto_petsc_opt.close()
    with pytest.raises(TypeError):
        configure_solver("auto", solver_options={"nonexistent_option": True})

    with pytest.raises(ValueError, match="Unknown direct solver"):
        configure_solver("nonexistent")
    with pytest.raises(ValueError, match="Unknown direct solver"):
        resolve_solver_class("nonexistent")

    # When no upper-view solver is available, both helpers reject upper view
    # instead of falling back to SuperLU.
    monkeypatch.setattr(configure_module, "cudss_available", False)
    monkeypatch.setattr(configure_module, "pardiso_available", False)
    with pytest.raises(ValueError, match="No available serial solver supports"):
        resolve_solver_class(
            "auto",
            matrix_dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        )
    with pytest.raises(ValueError, match="No available serial solver supports"):
        configure_solver(
            "auto",
            matrix_dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        )


def _make_subcomm() -> _SubCommunicator:
    """Creates a _SubCommunicator matching the active backend and
    CUDSS_COMM_LIB."""
    if xp.__name__ == "numpy":
        backend = "device_mpi"
    elif "nccl" in os.getenv("CUDSS_COMM_LIB", "").lower():
        backend = "nccl"
    else:
        backend = "host_mpi"
    return _SubCommunicator(comm, backend)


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
        a, _, b = _assemble_system(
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
        comm=_make_subcomm(),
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
def test_distributed_reuse_and_different_systems(
    n: int, m: int, solver_spec: WFSolverSpec
):
    """Tests distributed reuse of analysis/factorization and sequential
    new systems."""
    if not solver_spec.solver_type.supports_distributed:
        pytest.skip(
            f"{solver_spec.solver_type.__name__} does not support distributed solving."
        )

    fmt = solver_spec.solver_type.preferred_format
    a1, b1, a2, b2, b_odd, b_small = None, None, None, None, None, None
    if comm.rank == 0:
        a1, _, b1 = _assemble_system(
            n,
            m,
            sparse_format=fmt,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )
        a2, _, b2 = _assemble_system(
            n,
            2 * m,
            sparse_format=fmt,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )
        _, _, b_odd = _assemble_system(
            n,
            2 * m + 1,
            sparse_format=fmt,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )
        _, _, b_small = _assemble_system(
            n,
            1,
            sparse_format=fmt,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
        )

    a1 = comm.bcast(a1, root=0)
    b1 = comm.bcast(b1, root=0)
    a2 = comm.bcast(a2, root=0)
    b2 = comm.bcast(b2, root=0)
    b_odd = comm.bcast(b_odd, root=0)
    b_small = comm.bcast(b_small, root=0)

    section_sizes, __ = get_section_sizes(n, comm.size)
    section_offsets = [sum(section_sizes[:i]) for i in range(comm.size + 1)]
    local_rows = (section_offsets[comm.rank], section_offsets[comm.rank + 1])

    a1_local = a1[local_rows[0] : local_rows[1], :]
    b1_local = xp.require(
        b1[local_rows[0] : local_rows[1], :], requirements=solver_spec.order
    )
    a2_local = a2[local_rows[0] : local_rows[1], :]
    b2_local = xp.require(
        b2[local_rows[0] : local_rows[1], :], requirements=solver_spec.order
    )
    b_odd_local = xp.require(
        b_odd[local_rows[0] : local_rows[1], :], requirements=solver_spec.order
    )
    b_small_local = xp.require(
        b_small[local_rows[0] : local_rows[1], :], requirements=solver_spec.order
    )

    with solver_spec.solver_type(
        comm=_make_subcomm(),
        local_rows=local_rows,
        **solver_spec.solver_options,
    ) as solver:
        # 1. Solve first system and reuse factorization with varying
        #    nrhs (exact multiple, non-multiple larger, and smaller).
        indptr_before = a1_local.indptr.copy()
        indices_before = a1_local.indices.copy()
        solver.analyze(a1_local)
        solver.factorize(a1_local)
        assert xp.array_equal(a1_local.indptr, indptr_before)
        assert xp.array_equal(a1_local.indices, indices_before)
        x1_local = solver.solve(b1_local)
        x1 = xp.concatenate(comm.allgather(x1_local), axis=0)
        assert xp.allclose(a1 @ x1, b1, atol=1e-6)

        x1b_local = solver.solve(b2_local)
        x1b = xp.concatenate(comm.allgather(x1b_local), axis=0)
        assert xp.allclose(a1 @ x1b, b2, atol=1e-6)

        x1_odd_local = solver.solve(b_odd_local)
        x1_odd = xp.concatenate(comm.allgather(x1_odd_local), axis=0)
        assert xp.allclose(a1 @ x1_odd, b_odd, atol=1e-6)

        if m > 1:
            x1_small_local = solver.solve(b_small_local)
            x1_small = xp.concatenate(comm.allgather(x1_small_local), axis=0)
            assert xp.allclose(a1 @ x1_small, b_small, atol=1e-6)

        # 2. Update values in-place (constant indptr/indices) and reuse
        #    analysis.
        a1.data[:] *= 5
        a1_local.data[:] *= 5
        solver.factorize(a1_local)
        x1c_local = solver.solve(b1_local)
        x1c = xp.concatenate(comm.allgather(x1c_local), axis=0)
        assert xp.allclose(a1 @ x1c, b1, atol=1e-6)

        # 3. Re-analyze and solve a different distributed system.
        solver.analyze(a2_local)
        solver.factorize(a2_local)
        x2_local = solver.solve(b2_local)
        x2 = xp.concatenate(comm.allgather(x2_local), axis=0)
        assert xp.allclose(a2 @ x2, b2, atol=1e-6)


@pytest.mark.mpi(min_size=2)
def test_distributed_real_symmetric_system(n: int, m: int, solver_spec: WFSolverSpec):
    """Tests solving a distributed real symmetric system with upper
    view."""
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
        a, _, b = _assemble_system(
            n,
            m,
            sparse_format=fmt,
            order=solver_spec.order,
            use_banded=solver_spec.use_banded,
            dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        )

    a = comm.bcast(a, root=0)
    b = comm.bcast(b, root=0)

    section_sizes, __ = get_section_sizes(n, comm.size)
    section_offsets = [sum(section_sizes[:i]) for i in range(comm.size + 1)]
    local_rows = (section_offsets[comm.rank], section_offsets[comm.rank + 1])

    # Cut the local matrix to only include the upper triangular part, as
    # expected by the solver.
    a_local = sparse.triu(a, format=fmt)[local_rows[0] : local_rows[1], :]
    b_local = xp.require(
        b[local_rows[0] : local_rows[1], :],
        requirements=solver_spec.order,
    )

    with solver_spec.solver_type(
        matrix_dtype=xp.float64,
        matrix_property="symmetric_indefinite",
        matrix_view="upper",
        comm=_make_subcomm(),
        local_rows=local_rows,
        **solver_spec.solver_options,
    ) as solver:
        solver.analyze(a_local)
        solver.factorize(a_local)
        x_local = solver.solve(b_local)

    x = xp.concatenate(comm.allgather(x_local), axis=0)
    assert x.shape == (n, m)
    assert xp.allclose(a @ x, b, atol=1e-6)
