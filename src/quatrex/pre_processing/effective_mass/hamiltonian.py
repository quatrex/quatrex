# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Assemblese effective-mass Hamiltonian from a device mesh."""

import warnings

import meshio
import numpy as np
import skfem
from scipy import sparse
from skfem.helpers import dot, grad, mul

from qttools.utils.hdf5_utils import save_hdf5_dict
from quatrex.core.config import QuatrexConfig
from quatrex.core.constants import hbar, m_e
from quatrex.electrostatics.meshing import DeviceMesh

_DIM_TO_CELL_TYPE = {
    1: "line",
    2: "triangle",
    3: "tetra",
}

_GAMMA_KEY = "[0,0,0]"
_K_OPERATOR_NAMES = ("H1y", "H1z", "H2yy", "H2yz", "H2zz")


def _initialize_skfem_basis(
    mesh: meshio.Mesh,
    dim: int,
) -> tuple[skfem.Mesh, skfem.Basis]:
    """Builds a P1 skfem mesh and basis from a meshio mesh (1D, 2D or 3D).

    Parameters
    ----------
    mesh : meshio.Mesh
        Input meshio mesh containing coordinates and cell connectivity.
    dim : int
        Dimensionality of the device (1, 2, or 3).

    Returns
    -------
    sk_mesh : skfem.Mesh
        Initialized scikit-fem line, triangle, or tetrahedral mesh.
    basis : skfem.Basis
        Corresponding finite element basis.

    """
    if dim not in _DIM_TO_CELL_TYPE:
        raise ValueError(f"Unsupported dimensionality {dim}. Expected 1, 2, or 3.")

    cell_type = _DIM_TO_CELL_TYPE[dim]
    if cell_type not in mesh.cells_dict:
        raise ValueError(
            f"Mesh does not contain '{cell_type}' cells required for "
            f"dimensionality={dim}. Available: {list(mesh.cells_dict.keys())}."
        )

    points = np.asarray(mesh.points, dtype=float)
    elements = np.asarray(mesh.cells_dict[cell_type], dtype=int)

    if dim == 1:
        sk_mesh = skfem.MeshLine(points[:, :1].T, elements.T)
        basis = skfem.Basis(sk_mesh, skfem.ElementLineP1())
    elif dim == 2:
        sk_mesh = skfem.MeshTri(points[:, :2].T, elements.T)
        basis = skfem.Basis(sk_mesh, skfem.ElementTriP1())
    else:
        sk_mesh = skfem.MeshTet(points[:, :3].T, elements.T)
        basis = skfem.Basis(sk_mesh, skfem.ElementTetP1())

    return sk_mesh, basis


def _as_tensor(value, dim: int, *, name: str = "tensor") -> np.ndarray:
    """Maps scalar, length-3 diagonal, or (3, 3) input to a (3, 3) tensor.

    Parameters
    ----------
    value : float | array_like
        Input material parameter (scalar, length-3 diagonal, or 3x3 matrix).
    dim : int
        Dimensionality of the device (1, 2, or 3).

    Returns
    -------
    np.ndarray
        Effective-mass tensor with shape (3, 3).

    """
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 0:
        if arr <= 0.0:
            raise ValueError(f"{name} must be strictly positive.")
        return float(arr) * np.eye(3)

    if arr.ndim == 1:
        if arr.shape != (3,):
            raise ValueError(
                f"{name} diagonal vector must have length 3, got {arr.shape}."
            )
        if np.any(arr <= 0.0):
            raise ValueError(f"{name} diagonal entries must be strictly positive.")
        return np.diag(arr)

    if arr.ndim == 2:
        if arr.shape != (3, 3):
            raise ValueError(f"{name} tensor must have shape (3, 3), got {arr.shape}.")
        return arr

    raise ValueError(
        f"Invalid {name} input: expected scalar, length-3 vector, or (3, 3) matrix."
    )


def _inverse_mass_tensor(m_star, dim: int) -> np.ndarray:
    """Computes the (3, 3) inverse effective-mass tensor."""

    return np.linalg.inv(_as_tensor(m_star, dim, name="effective mass"))


def _build_material_quadtrature_fields(
    basis: skfem.Basis,
    device_mesh: DeviceMesh,
    config: QuatrexConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Maps region and contact material properties onto quadrature points.

    Regions without ''effective_mass'' are skipped. Unassigned volume elements fall back to ``m* = 1`` and ``band_offset = 0``.

    Parameters
    ----------
    basis : skfem.Basis
        Finite element basis for the device mesh.
    device_mesh : DeviceMesh
        Generated device mesh with region-to-element mappings.
    config : QuatrexConfig
        The configuration object containing all the necessary parameters.

    Returns
    -------
     inv_m_qp : np.ndarray
        Inverse effective-mass tensor at quadrature points, shape ''(3, 3, nelems, nqp)''.
    v_qp : np.ndarray
        Conduction-band offsets at quadrature points, shape ''(nelems, nqp)''.

    """
    dim = basis.mesh.dim()
    nelems = basis.mesh.nelements
    nqp = basis.X.shape[1]
    cell_type = _DIM_TO_CELL_TYPE[dim]
    region_elements_inds = device_mesh.region_element_inds

    inv_m_qp = np.zeros((3, 3, nelems, nqp), dtype=float)
    v_qp = np.zeros((nelems, nqp), dtype=float)
    assigned = np.zeros(nelems, dtype=bool)

    for region in config.device.geometry.regions or []:
        if region.properties is None or region.properties.effective_mass is None:
            continue

        elem_idx = region_elements_inds.get(region.name, np.array([], dtype=int))
        if elem_idx.size == 0:
            warnings.warn(
                f"Region '{region.name}' has effective_mass but no '{cell_type}' "
                f"elements in the mesh physical groups; skipping.",
                stacklevel=2,
            )
            continue

        inv_m = _inverse_mass_tensor(region.properties.effective_mass, dim)
        band_offset = (
            0.0
            if region.properties.band_offset is None
            else float(region.properties.band_offset)
        )

        inv_m_qp[:, :, elem_idx, :] = inv_m[:, :, None, None]
        v_qp[elem_idx, :] = band_offset
        assigned[elem_idx] = True

    region_by_name = {
        region.name: region for region in (config.device.geometry.regions or [])
    }
    for contact in config.device.contacts or []:
        lead_name = f"lead-{contact.name}"
        elem_idx = region_elements_inds.get(lead_name, np.array([], dtype=int))
        if elem_idx.size == 0:
            continue

        attached_region = (
            region_by_name.get(contact.attach_to) if contact.attach_to else None
        )
        eff_mass = contact.effective_mass
        if eff_mass is None and attached_region and attached_region.properties:
            eff_mass = attached_region.properties.effective_mass

        if eff_mass is None:
            warnings.warn(
                f"Contact lead '{lead_name}' has no effective_mass. using m*=1",
                stacklevel=2,
            )
            inv_m = np.eye(3)
        else:
            inv_m = _inverse_mass_tensor(eff_mass, dim)

        band_offset = contact.band_offset
        if band_offset is None and attached_region and attached_region.properties:
            band_offset = attached_region.properties.band_offset
        band_offset = 0.0 if band_offset is None else float(band_offset)

        inv_m_qp[:, :, elem_idx, :] = inv_m[:, :, None, None]
        v_qp[elem_idx, :] = band_offset
        assigned[elem_idx] = True

    if not np.all(assigned):
        n_unassigned = int(np.sum(~assigned))
        warnings.warn(
            f"{n_unassigned} volume elements have no effective_mass; "
            "using m*=1 and band_offset=0.",
            stacklevel=2,
        )
        unassigned = np.flatnonzero(~assigned)
        inv_m_qp[:, :, unassigned, :] = np.eye(3)[:, :, None, None]

    return inv_m_qp, v_qp


def _assemble_bdd_hamiltonian(
    basis: skfem.Basis, inv_m_qp: np.ndarray, v_qp: np.ndarray
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict[str, sparse.csr_matrix]]:
    """ "Assembles the BenDaniel-Duke Hamiltonian H0, overlap S, and k-operators.

    Parameters
    ----------
    basis : skfem.Basis
        Finite element basis for the device mesh.
    inv_m_qp : np.ndarray
        Inverse effective-mass tensor at quadrature points, shape ''(3, 3, nelems, nqp)''.
    v_qp : np.ndarray
        Conduction-band offsets at quadrature points, shape ''(nelems, nqp)''.

    Returns
    -------
    hamiltonian : sparse.csr_matrix
        Zero-wavevector Hamiltonian matrix H0.
    overlap : sparse.csr_matrix
        Finite element overlap matrix S.
    k_operators : dict[str, sparse.csr_matrix]
        Active transverse k-point operators (e.g. ''H1y'', ''H1z'', ''H2yy'', ''H2yz'', ''H2zz'').

    """

    dim = basis.mesh.dim()

    @skfem.BilinearForm
    def kinetic_and_pot(u, v, w):
        gu, gv = grad(u), grad(v)
        # 1D: promote grad to shape (1, ...)
        if gu.ndim == 2:
            gu = gu[None, :, :]
            gv = gv[None, :, :]
        kinetic = (hbar**2 / (2.0 * m_e)) * dot(mul(w["inv_m"], gu), gv)
        pot = w["V"] * u * v
        return kinetic + pot

    @skfem.BilinearForm
    def overlap(u, v, w):
        return u * v

    @skfem.BilinearForm
    def transverse_mass(u, v, w):
        return (hbar**2 / (2.0 * m_e)) * w["inv_m"] * u * v

    hamiltonian = kinetic_and_pot.assemble(
        basis, inv_m=inv_m_qp[:dim, :dim], V=v_qp
    ).tocsr()
    overlap = overlap.assemble(basis).tocsr()

    k_operators: dict[str, sparse.csr_matrix] = {}

    if dim == 2:
        inv_m_perp_z = inv_m_qp[:2, 2]
        inv_m_z_perp = inv_m_qp[2, :2]
        if np.any(np.abs(inv_m_perp_z) > 0.0) or np.any(np.abs(inv_m_z_perp) > 0.0):

            @skfem.BilinearForm
            def linear_k_2d(u, v, w):
                return (hbar**2 / (2.0 * m_e)) * (
                    v * dot(w["inv_m_z_perp"], grad(u))
                    - u * dot(w["inv_m_perp_z"], grad(v))
                )

            k1z = linear_k_2d.assemble(
                basis, inv_m_z_perp=inv_m_z_perp, inv_m_perp_z=inv_m_perp_z
            ).tocsr()
            k_operators["H1z"] = -1j * k1z

        k_operators["H2zz"] = transverse_mass.assemble(
            basis, inv_m=inv_m_qp[2, 2]
        ).tocsr()

    elif dim == 1:

        @skfem.BilinearForm
        def linear_k_1d(u, v, w):
            gu, gv = grad(u), grad(v)
            if gu.ndim == 3:
                gu = gu[0]
                gv = gv[0]
            return (hbar**2 / (2.0 * m_e)) * (
                v * w["inv_m_a_x"] * gu - u * w["inv_m_x_a"] * gv
            )

        for axis, name in ((1, "y"), (2, "z")):
            inv_m_x_a = inv_m_qp[0, axis]
            inv_m_a_x = inv_m_qp[axis, 0]
            if np.any(np.abs(inv_m_x_a) > 0.0) or np.any(np.abs(inv_m_a_x) > 0.0):
                k1 = linear_k_1d.assemble(
                    basis, inv_m_a_x=inv_m_a_x, inv_m_x_a=inv_m_x_a
                ).tocsr()
                k_operators[f"H1{name}"] = -1j * k1

        k_operators["H2yy"] = transverse_mass.assemble(
            basis, inv_m=inv_m_qp[1, 1]
        ).tocsr()
        k_operators["H2zz"] = transverse_mass.assemble(
            basis, inv_m=inv_m_qp[2, 2]
        ).tocsr()

        inv_m_yz_sum = inv_m_qp[1, 2] + inv_m_qp[2, 1]
        if np.any(np.abs(inv_m_yz_sum) > 0.0):
            k_operators["H2yz"] = transverse_mass.assemble(
                basis, inv_m=inv_m_yz_sum
            ).tocsr()

    return hamiltonian, overlap, k_operators


def assemble_hamiltonian(config: QuatrexConfig) -> None:
    """Assembles and saves effective-mass Hamiltonian, overlap, and k-operators.

    Writes ''hamiltonian.h5'', ''overlap.h5'', and any active ''hamiltonian_H*.h5'' operator files into ''config.input_dir''.

    Parameters
    ----------
    config : QuatrexConfig
        The configuration object containing all the necessary parameters.
    """

    dim = config.device.geometry.dimensionality
    device_mesh = DeviceMesh.from_config(config)

    __, basis = _initialize_skfem_basis(device_mesh.mesh, dim)
    inv_m_qp, v_qp = _build_material_quadtrature_fields(basis, device_mesh, config)
    hamiltonian, overlap, k_operators = _assemble_bdd_hamiltonian(basis, inv_m_qp, v_qp)

    input_dir = config.input_dir
    input_dir.mkdir(parents=True, exist_ok=True)

    save_hdf5_dict(str(input_dir / "hamiltonian.h5"), {_GAMMA_KEY: hamiltonian})
    save_hdf5_dict(str(input_dir / "overlap.h5"), {_GAMMA_KEY: overlap})

    saved_k_names = []
    for name in _K_OPERATOR_NAMES:
        op_path = input_dir / f"hamiltonian_{name}.h5"
        if name in k_operators:
            save_hdf5_dict(str(op_path), {_GAMMA_KEY: k_operators[name]})
            saved_k_names.append(name)
        elif op_path.exists():
            op_path.unlink()
    hk_msg = (
        f" and k-operators ({saved_k_names}) to hamiltonian_H*.h5"
        if saved_k_names
        else ""
    )

    print(
        f"Saved effective-mass Hamiltonian ({hamiltonian.shape[0]} DOFs) to "
        f"{input_dir / 'hamiltonian.h5'}, overlap to {input_dir / 'overlap.h5'}"
        f"{hk_msg}.",
        flush=True,
    )
