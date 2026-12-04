# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import numpy as np
import pytest

from qttools import sparse, xp
from qttools.kernels import inplace


@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("shape", [(50, 50)])
@pytest.mark.parametrize("int64", [False, True])
@pytest.mark.parametrize("double", [False, True])
def test_scatter_add_scaled(
    shape: tuple[int, int],
    conjugate: bool,
    int64: bool,
    double: bool,
):

    assert shape[0] == shape[1], "shape must be square for this test."

    rng = np.random.default_rng(42)

    a = sparse.random(*shape, density=0.2, format="csr") + 1j * sparse.random(
        *shape, density=0.2, format="csr"
    )
    b = sparse.random(*shape, density=0.2, format="csr") + 1j * sparse.random(
        *shape, density=0.2, format="csr"
    )

    # make a superset of the indices of b in a
    a = (a + b).tocoo()
    b = b.tocoo()

    flat_a = a.row * shape[1] + a.col
    flat_b = b.row * shape[1] + b.col

    sort_a = xp.argsort(flat_a)
    sort_b = xp.argsort(flat_b)

    sorted_flat_a = flat_a[sort_a]
    sorted_flat_b = flat_b[sort_b]

    sorted_match_positions = xp.searchsorted(sorted_flat_a, sorted_flat_b)

    inds = xp.ascontiguousarray(sort_a[sorted_match_positions])

    b_data_sorted = xp.ascontiguousarray(b.data[sort_b])

    if double:
        alpha = rng.uniform(0.1, 1.0)
    else:
        alpha = rng.uniform(0.1, 1.0) + 1j * rng.uniform(0.1, 1.0)

    a_copy = a.copy()

    if int64:
        inds = inds.astype(xp.int64)
    else:
        inds = inds.astype(xp.int32)

    inplace.scatter_add_scaled(
        a.data, b_data_sorted, inds, alpha=alpha, conjugate=conjugate
    )

    ref = a_copy + alpha * (b.conj() if conjugate else b)

    assert xp.allclose(a.toarray(), ref.toarray())


@pytest.mark.parametrize("fmt", ["csr", "coo"])
@pytest.mark.parametrize("matrix_complex", [False, True])
@pytest.mark.parametrize("alpha_complex", [False, True])
@pytest.mark.parametrize("int64", [False, True])
@pytest.mark.parametrize("row_offset", [0, 17])
@pytest.mark.parametrize("strided_phi", [False, True])
def test_add_bond_resolved_current(
    fmt: str,
    matrix_complex: bool,
    alpha_complex: bool,
    int64: bool,
    row_offset: int,
    strided_phi: bool,
):
    rng = np.random.default_rng(123)

    num_global_rows = 60
    num_local_rows = 23
    num_modes = 11

    # Create a rectangular local slice of a sparse matrix.
    mat_real = sparse.random(
        num_local_rows, num_global_rows, density=0.25, format="coo", random_state=42
    )
    if matrix_complex:
        mat_imag = sparse.random(
            num_local_rows,
            num_global_rows,
            density=0.25,
            format="coo",
            random_state=43,
        )
        system_matrix = (mat_real + 1j * mat_imag).astype(xp.complex128)
    else:
        system_matrix = mat_real.astype(xp.float64)

    system_matrix = system_matrix.tocsr() if fmt == "csr" else system_matrix.tocoo()

    idx_dtype = xp.int64 if int64 else xp.int32
    if fmt == "csr":
        system_matrix.indptr = system_matrix.indptr.astype(idx_dtype)
        system_matrix.indices = system_matrix.indices.astype(idx_dtype)
    else:
        system_matrix.row = system_matrix.row.astype(idx_dtype)
        system_matrix.col = system_matrix.col.astype(idx_dtype)

    phi_full = xp.asarray(
        rng.standard_normal((num_global_rows, num_modes * 2))
        + 1j * rng.standard_normal((num_global_rows, num_modes * 2)),
        dtype=xp.complex128,
    )
    phi = phi_full[:, 1::2] if strided_phi else phi_full[:, :num_modes]

    alpha = (
        rng.uniform(-2.0, 2.0) + 1j * rng.uniform(-2.0, 2.0)
        if alpha_complex
        else rng.uniform(-2.0, 2.0)
    )

    initial_current = xp.asarray(
        rng.standard_normal(system_matrix.nnz), dtype=xp.float64
    )
    current = initial_current.copy()

    inplace.add_bond_resolved_current(
        current,
        system_matrix,
        phi,
        row_offset=row_offset,
        alpha=alpha,
    )

    # Reference computation on dense arrays.
    coo = system_matrix.tocoo()
    rows = coo.row + row_offset
    cols = coo.col
    # Compute sum_k conj(phi[row, k]) * phi[col, k]
    overlap = xp.sum(phi[rows, :].conj() * phi[cols, :], axis=1)
    expected = initial_current + xp.imag(alpha * overlap * coo.data)

    assert xp.allclose(current, expected)


@pytest.mark.parametrize("fmt", ["csr", "coo"])
def test_add_bond_resolved_current_empty_modes(fmt: str):
    system_matrix = sparse.random(10, 20, density=0.3, format=fmt, random_state=7)
    current = xp.ones(system_matrix.nnz, dtype=xp.float64)
    expected = current.copy()
    phi = xp.zeros((20, 0), dtype=xp.complex128)

    inplace.add_bond_resolved_current(
        current, system_matrix, phi, row_offset=5, alpha=2.5
    )

    assert xp.array_equal(current, expected)
