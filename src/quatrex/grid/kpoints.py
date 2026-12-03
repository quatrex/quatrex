# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Includes function to construct a Monkhorst-Pack grid of k-points."""

import numpy as np

from qttools import NDArray
from qttools.comm import comm
from quatrex.core.config import QuatrexConfig
from quatrex.core.constants import hbar, k_B, m_e


def monkhorst_pack(
    size: tuple[int] | NDArray, shift: tuple[float] | NDArray
) -> NDArray:
    """Constructs a Monkhorst-Pack grid of k-points.

    This is implemented to produce arbitrary dimensions of k-point grids.

    Parameters
    ----------
    size : tuple[int] | NDArray
        Grid dimensions specifying the number of
        k-points along each reciprocal lattice direction.
    shift : tuple[float] | NDArray
        Shift of the grid in each direction. Each component should be in the range (-1, 1).

    Returns
    -------
    kpts : NDArray
        Array of k-points with shape (nx*ny*nz, 3). Each row contains
        the (kx, ky, kz) coordinates of a k-point in reduced units.

    """
    kpts = np.moveaxis(np.indices(size), 0, -1).reshape((-1, len(size)))
    return (kpts + 0.5) / size - 0.5 + np.array(shift)


def _leggauss(n: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights mapped from [-1, 1] to [a, b]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def _transverse_masses(value) -> tuple[float, float]:
    """Returns diagonal transverse masses (m_y, m_z) from scalar, vector, or matrix."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        val = float(arr)
        return val, val
    diag = np.diag(arr) if arr.ndim == 2 else arr
    m_y = float(diag[1]) if len(diag) > 1 else 1.0
    m_z = float(diag[2]) if len(diag) > 2 else 1.0
    return m_y, m_z


def continuum_k_grid(config: QuatrexConfig) -> tuple[np.ndarray, np.ndarray]:
    """Builds a Gauss-Legendre transverse k-grid for effective-mass models.

    Parameters
    ----------
    config : QuatrexConfig
        The configuration object containing all the necessary parameters
        for building the k-point grid.

    Returns
    -------
    kpoints : np.ndarray
        Transverse k-points with shape (num_kpoints, 3) in in Å^-1, with Gamma (0, 0, 0) prepended at index 0.
    weights : np.ndarray
        Symmetry-folded quadrature weights with shape (num_kpoints,) (zero at the perpended Gamma entry).

    """
    dim = config.device.geometry.dimensionality
    n_ky = int(config.device.kpoint_grid[1])
    n_kz = int(config.device.kpoint_grid[2])

    schroedinger_cfg = getattr(config, "schroedinger", None)
    E_F = getattr(schroedinger_cfg, "fermi_level", None) if schroedinger_cfg else None

    if (
        dim == 3
        or (dim == 2 and n_kz == 1)
        or (dim == 1 and n_ky == 1 and n_kz == 1)
        or E_F is None
    ):
        kpoints = np.zeros((1, 3), dtype=float)
        weights = np.ones(1, dtype=float)
    else:
        T = float(schroedinger_cfg.temperature)
        alpha = float(schroedinger_cfg.energy_cutoff)
        E_cut = max(float(E_F) + alpha * k_B * T, alpha * k_B * T)

        masses = [
            _transverse_masses(r.properties.effective_mass)
            for r in (config.device.geometry.regions or [])
            if r.properties and r.properties.effective_mass is not None
        ]

        m_y_max = max((m_y for m_y, _ in masses), default=1.0)
        m_z_max = max((m_z for _, m_z in masses), default=1.0)

        k_z_max = float(np.sqrt(2.0 * m_e * m_z_max * E_cut / hbar**2))
        kz, wz = _leggauss(n_kz, 0.0, k_z_max)

        if dim == 2:
            kpoints = np.column_stack([np.zeros(n_kz), np.zeros(n_kz), kz])
            weights = 2.0 * wz
        else:
            k_y_max = float(np.sqrt(2.0 * m_e * m_y_max * E_cut / hbar**2))
            ky, wy = _leggauss(n_ky, -k_y_max, k_y_max)
            ky_g, kz_g = np.meshgrid(ky, kz, indexing="ij")
            kpoints = np.column_stack(
                [np.zeros(n_ky * n_kz), ky_g.ravel(), kz_g.ravel()]
            )
            weights = 2.0 * (wy[:, None] * wz[None, :]).ravel()

        # Prepend Gamma (0, 0, 0) with zero integration weight so energies[0] is always Gamma
        kpoints = np.vstack([np.zeros((1, 3), dtype=float), kpoints])
        weights = np.concatenate([[0.0], weights])

    if comm.rank == 0 and hasattr(config, "output_dir"):
        config.output_dir.mkdir(parents=True, exist_ok=True)
        np.save(config.output_dir / "kpoints.npy", kpoints)
        np.save(config.output_dir / "kpoint_weights.npy", weights)
    return kpoints, weights
