# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import numpy as np
import pytest

from qttools import NDArray, sparse, xp
from qttools.nevp import NEVP, Beyn, FeastBeyn, Full


def test_nevp(a_xx: tuple[NDArray, ...], nevp: NEVP):
    """Tests that the subspace NEVP solver returns the correct result."""
    ws, vs = nevp(a_xx)

    a_ji, a_ii, a_ij = a_xx
    residuals = []
    for e in range(ws.shape[0]):
        for k in range(ws.shape[1]):
            w = ws[e, k]
            v = vs[e, :, k] / xp.linalg.norm(vs[0, :, k])
            with np.errstate(divide="ignore", invalid="ignore"):
                residuals.append(
                    xp.linalg.norm((a_ji[e] / w + a_ii[e] + a_ij[e] * w) @ v)
                    / xp.linalg.norm(w)
                )

    residuals = xp.nan_to_num(xp.array(residuals))

    # Filter outlier eigenmodes (robust Z-score method).
    median = xp.median(residuals)
    median_abs_deviation = xp.median(xp.abs(residuals - median))
    z_scores = 0.6745 * (residuals - median) / median_abs_deviation
    spurious_mask = xp.abs(z_scores) > 30  # Very generous threshold.

    # assert some eigenvalues were found
    assert not xp.all(spurious_mask)

    assert residuals[~spurious_mask].max() < 1e-5


@pytest.mark.parametrize("reduce", [False, True])
@pytest.mark.parametrize("provide_sparsity", [False, True])
def test_full(a_xx: tuple[NDArray, ...], reduce: bool, provide_sparsity: bool):
    """Tests that the full NEVP solver returns the correct result."""

    a_xx = tuple(a_x.copy() for a_x in a_xx)

    if reduce:
        size = a_xx[0].shape[-1]
        # Introduce some zero columns in a_ji and a_ij
        a_xx[0][..., : size // 2] = 0
        a_xx[2][..., size // 2 :] = 0

    a_xx_sparsity = None
    if provide_sparsity:
        if len(a_xx[0].shape) > 2:
            a_xx_sparsity = tuple(sparse.csc_matrix(a_x[0]) for a_x in a_xx)
        else:
            a_xx_sparsity = tuple(sparse.csc_matrix(a) for a in a_xx)

    full_nevp = Full(a_xx_sparsity=a_xx_sparsity, reduce=reduce)
    ws, vs = full_nevp(a_xx)

    a_ji, a_ii, a_ij = a_xx
    residuals = []
    for e in range(ws.shape[0]):
        for k in range(ws.shape[1]):
            w = ws[e, k]
            v = vs[e, :, k] / xp.linalg.norm(vs[0, :, k])
            with np.errstate(divide="ignore", invalid="ignore"):
                residuals.append(
                    xp.linalg.norm((a_ji[e] / w + a_ii[e] + a_ij[e] * w) @ v)
                    / xp.linalg.norm(w)
                )

    residuals = xp.nan_to_num(xp.array(residuals))

    # Filter outlier eigenmodes (robust Z-score method).
    median = xp.median(residuals)
    median_abs_deviation = xp.median(xp.abs(residuals - median))
    z_scores = 0.6745 * (residuals - median) / median_abs_deviation
    spurious_mask = xp.abs(z_scores) > 30  # Very generous threshold.

    # assert some eigenvalues were found
    assert not xp.all(spurious_mask)

    assert residuals[~spurious_mask].max() < 1e-5


def _residuals_in_annulus(
    a_xx: tuple[NDArray, ...], ws: NDArray, vs: NDArray, r_i: float, r_o: float
) -> NDArray:
    """Returns the residuals of all eigenpairs inside the annulus."""
    a_ji, a_ii, a_ij = a_xx
    residuals = []
    for e in range(ws.shape[0]):
        for k in range(ws.shape[1]):
            w = ws[e, k]
            if not r_i < xp.abs(w) < r_o:
                continue
            v = vs[e, :, k] / xp.linalg.norm(vs[e, :, k])
            residuals.append(xp.linalg.norm((a_ji[e] / w + a_ii[e] + a_ij[e] * w) @ v))
    return xp.array(residuals)


def _num_eigenvalues_in_annulus(
    a_xx: tuple[NDArray, ...], r_i: float, r_o: float
) -> NDArray:
    """Counts the eigenvalues inside the annulus with the full solver."""
    ws, __ = Full()(a_xx)
    abs_ws = xp.abs(ws)
    return xp.sum((abs_ws > r_i) & (abs_ws < r_o), axis=-1)


def test_feast_beyn_eigenvalue_count(a_xx: tuple[NDArray, ...]):
    """Tests the argument-principle count of eigenvalues."""
    r_o, r_i = 10, 0.8
    feast_beyn = FeastBeyn(r_o=r_o, r_i=r_i, num_quad_points=32)
    counts = feast_beyn._count_eigenvalues(a_xx, feast_beyn._compute_inverses(a_xx))
    assert xp.all(counts == _num_eigenvalues_in_annulus(a_xx, r_i, r_o))


def test_feast_beyn_finds_all_eigenpairs(a_xx: tuple[NDArray, ...]):
    """Tests that all eigenpairs in the annulus are found and accurate."""
    r_o, r_i = 10, 0.8
    ws, vs = FeastBeyn(r_o=r_o, r_i=r_i, num_quad_points=16)(a_xx)

    abs_ws = xp.abs(ws)
    num_found = xp.sum((abs_ws > r_i) & (abs_ws < r_o), axis=-1)
    assert xp.all(num_found == _num_eigenvalues_in_annulus(a_xx, r_i, r_o))

    # No spurious eigenpairs are returned.
    assert _residuals_in_annulus(a_xx, ws, vs, r_i, r_o).max() < 1e-6


def test_feast_beyn_improves_on_beyn(a_xx: tuple[NDArray, ...]):
    """Tests that the FEAST iterations improve on plain Beyn."""
    r_o, r_i, num_quad_points = 5, 0.8, 8
    ws, vs = FeastBeyn(r_o=r_o, r_i=r_i, num_quad_points=num_quad_points)(a_xx)
    residuals_feast = _residuals_in_annulus(a_xx, ws, vs, r_i, r_o)

    ws, vs = Beyn(r_o=r_o, r_i=r_i, m_0=ws.shape[-1], num_quad_points=num_quad_points)(
        a_xx
    )
    residuals_beyn = _residuals_in_annulus(a_xx, ws, vs, r_i, r_o)

    assert residuals_feast.max() < 1e-6
    assert residuals_feast.max() < residuals_beyn.max()


def test_feast_beyn_fixed_subspace(a_xx: tuple[NDArray, ...]):
    """Tests that a user-given subspace size is respected."""
    ws, vs = FeastBeyn(r_o=10, r_i=0.8, num_quad_points=16, m_0=20)(a_xx)
    assert ws.shape[-1] == 20
    assert vs.shape[-1] == 20


@pytest.mark.parametrize("contour_batch_size", [None, 5])
def test_beyn_eigenvalue_count(a_xx: tuple[NDArray, ...], contour_batch_size):
    """Tests the argument-principle count during Beyn's contour integration."""
    r_o, r_i = 10, 0.8
    beyn = Beyn(
        r_o=r_o,
        r_i=r_i,
        m_0=None,
        num_quad_points=32,
        contour_batch_size=contour_batch_size,
    )
    a_xx_b = tuple(a_x.reshape(-1, *a_x.shape[-2:]) for a_x in a_xx)
    __, __, counts = beyn._contour_integrate(a_xx_b, count=True)
    assert xp.all(counts == _num_eigenvalues_in_annulus(a_xx_b, r_i, r_o))


@pytest.mark.parametrize("use_qr", [False, True])
def test_beyn_auto_subspace(a_xx: tuple[NDArray, ...], use_qr: bool):
    """Tests that Beyn with an estimated subspace finds all eigenpairs."""
    r_o, r_i = 10, 0.8
    beyn = Beyn(r_o=r_o, r_i=r_i, m_0=None, num_quad_points=32, use_qr=use_qr)
    ws, vs = beyn(a_xx)

    num_eigs = _num_eigenvalues_in_annulus(a_xx, r_i, r_o)
    d = a_xx[0].shape[-1]
    expected_m = min(max(int(np.ceil(1.5 * int(num_eigs.max()))), min(20, d)), d)
    assert ws.shape[-1] == expected_m
    assert vs.shape[-1] == expected_m
    assert beyn.m_0 is None

    # Every eigenvalue inside the annulus is recovered. Plain Beyn may
    # additionally return spurious eigenvalues, so no equality here.
    ws_ref, __ = Full()(a_xx)
    for e in range(ws.shape[0]):
        abs_ref = xp.abs(ws_ref[e])
        for w in ws_ref[e][(abs_ref > r_i) & (abs_ref < r_o)]:
            assert xp.min(xp.abs(ws[e] - w)) < 1e-3 * max(abs(w), 1)
