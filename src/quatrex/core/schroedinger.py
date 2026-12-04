# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Includes the core class for Schroedinger calculations."""

import numpy as np

from qttools import NDArray, sparse, xp
from qttools.comm import comm
from qttools.profiling import Profiler
from quatrex.core.config import QuatrexConfig
from quatrex.core.constants import k_B
from quatrex.core.transport import TransportSolver
from quatrex.device import SchroedingerDevice
from quatrex.electrostatics.assembly import initialize_mesh

profiler = Profiler()


class Schroedinger(TransportSolver):

    def __init__(self, config: QuatrexConfig, device: SchroedingerDevice) -> None:
        """Initializes the Schroedinger solver."""

        self.device = device
        self.config = config

        self.num_orbitals = device.hamiltonians[0, 0, 0].shape[0]
        self.energies: NDArray | None = None
        self.wavefunctions: NDArray | None = None
        self._current_overlap: sparse.spmatrix | None = None
        self._interior_proj: sparse.csr_matrix | None = None

        self.solver = sparse.linalg.spsolve

        if self.config.material_model == "effective-mass":
            dim = (
                config.device.geometry.dimensionality
                if (config.device and config.device.geometry)
                else 3
            )

            sk_mesh, _ = initialize_mesh(device.mesh, dim=dim)
            boundary_nodes = sk_mesh.boundary_nodes()
            interior_nodes = np.setdiff1d(np.arange(self.num_orbitals), boundary_nodes)
            if interior_nodes.size == 0:
                raise ValueError(
                    "No interior mesh nodes remain after applying Dirichlet boundary conditions."
                )
            n_int = len(interior_nodes)
            self._interior_proj = sparse.csr_matrix(
                (
                    xp.ones(n_int, dtype=xp.float64),
                    (xp.arange(n_int), xp.asarray(interior_nodes)),
                ),
                shape=(n_int, self.num_orbitals),
            )

    def _assemble_system_operator(
        self,
        kpoint: NDArray,
    ) -> tuple[sparse.linalg.LinearOperator, float]:
        """Assembles the shift-invert operator ''(H(k) - sigma * S)^(-1) S''.

        Parameters
        ----------
        kpoint: NDArray
            Reciprocal-space point at which to evalute the Hamiltonian and overlap matrices.

        Returns
        -------
        operator: sparse.linalg.LinearOperator
            Shift-invert lineart operator passed to ''sparse.linalg.eigs''.
        sigma: float
            Spectral shift used in ''H(k) -sigma * S''.
        """
        if self.config.material_model == "effective-mass":
            hamiltonian = self.device.hamiltonians[(0, 0, 0)].copy()
            overlap = self.device.overlap_matrices[(0, 0, 0)]
            ky, kz = float(kpoint[1]), float(kpoint[2])
            k_ops = getattr(self.device, "k_operators", {})
            for name, coeff in (
                ("H1y", ky),
                ("H1z", kz),
                ("H2yy", ky * ky),
                ("H2yz", ky * kz),
                ("H2zz", kz * kz),
            ):
                if coeff != 0.0 and name in k_ops:
                    hamiltonian = hamiltonian + coeff * k_ops[name]
        else:
            hamiltonian = None
            for r, h_r in self.device.hamiltonians.items():
                phase_factor = np.exp(2j * np.pi * np.dot(kpoint, r))
                if hamiltonian is None:
                    hamiltonian = h_r * phase_factor
                else:
                    hamiltonian += h_r * phase_factor

            overlap = None
            for r, s_r in self.device.overlap_matrices.items():
                phase_factor = np.exp(2j * np.pi * np.dot(kpoint, r))
                if overlap is None:
                    overlap = s_r * phase_factor
                else:
                    overlap += s_r * phase_factor

        overlap = overlap + sparse.triu(overlap, k=1).conj().T
        hamiltonian = hamiltonian + sparse.triu(hamiltonian, k=1).conj().T

        if self.device.potential is not None:
            hamiltonian += 0.5 * (
                overlap.multiply(self.device.potential[:, None])
                + overlap.multiply(self.device.potential[None, :])
            )

        if self.device.potential is not None:
            sigma = float(xp.min(self.device.potential)) - 0.5
        else:
            sigma = -0.5

        P = self._interior_proj
        hamiltonian = P @ hamiltonian @ P.T
        overlap = P @ overlap @ P.T

        schifted_matrix = (hamiltonian - sigma * overlap).tocsc()
        overlap = overlap.tocsr()
        lu = sparse.linalg.splu(schifted_matrix)

        def matvec(x: NDArray) -> NDArray:
            return lu.solve(overlap @ x)

        n_dofs = hamiltonian.shape[0]

        operator = sparse.linalg.LinearOperator(
            shape=(n_dofs, n_dofs),
            matvec=matvec,
            dtype=schifted_matrix.dtype,
        )

        self._current_overlap = overlap

        return operator, sigma

    def set_potential(self, potential: NDArray):
        """Sets the potential for the Schroedinger calculation.

        This method can be used to update the potential for
        self-consistent calculations.

        Parameters
        ----------
        potential : NDArray
            The new potential values to be set in the system matrix.

        """
        if self.config.material_model == "effective-mass":
            self.device.potential = xp.asarray(potential, dtype=xp.float64)
            return

        if potential.shape[0] == self.device.atom_coordinates.shape[0]:
            # Upscale the potential to the number of orbitals
            orbitals_per_atom = [
                self.config.device.num_orbitals_per_atom.get(species, 1)
                for species in self.device.atomic_species
            ]
            potential = xp.repeat(potential, orbitals_per_atom, axis=0)

        self.device.potential = potential

    def get_charge_density(self) -> NDArray:
        """Computes the nodal electron charge density (in Å^-3).

        Integrates Fermi-Dirac weighted state probabilities over all
        device k-points using ``self.device.kpoint_weights``.

        Returns
        -------
        charge_density : NDArray
            The computed electron charge density for the device.

        """
        if self.energies is None or self.wavefunctions is None:
            raise ValueError("Schroedinger solver has not been run yet.")

        E_F = self.config.schroedinger.fermi_level
        T = float(self.config.schroedinger.temperature)
        if E_F is None:
            raise ValueError(
                "schroedinger.fermi_level is required to compute charge density."
            )

        g_s = 2.0  # Spin degeneracy

        dim = (
            self.config.device.geometry.dimensionality
            if self.config.device and self.config.device.geometry
            else 3
        )

        prefactor = 1.0 / (2.0 * xp.pi) ** (3 - dim)

        overlap = self.device.overlap_matrices[(0, 0, 0)]
        overlap = sparse.triu(overlap) + sparse.triu(overlap, k=1).T
        V = xp.asarray(overlap.real.sum(axis=1)).ravel()

        num_kpoints = len(self.energies)
        charge_density = xp.zeros(self.num_orbitals, dtype=xp.float64)

        for k in range(num_kpoints):
            energies_k = self.energies[k]
            wavefunctons_k = self.wavefunctions[k]

            if T > 0.0:
                eta = (E_F - energies_k) / (k_B * T)
                occ = g_s / (1.0 + xp.exp(-eta))
            else:
                occ = xp.where(energies_k <= E_F, g_s, 0.0)
            occ = xp.asarray(occ).ravel()

            prob_density = xp.abs(wavefunctons_k) ** 2
            kweights = float(self.device.kpoint_weights[k])

            mode_norm = xp.sum(V[:, None] * prob_density, axis=0)
            valid_modes = mode_norm > 0
            if xp.any(valid_modes):
                prob_density[:, valid_modes] /= mode_norm[None, valid_modes]

            charge_density += (
                prefactor * kweights * xp.sum(prob_density * occ[None, :], axis=1)
            )

        if comm.rank == 0 and hasattr(self.config, "output_dir"):
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            xp.save(
                self.config.output_dir / "charge_density.npy",
                charge_density,
            )

        return charge_density

    def run(self) -> None:
        """Runs the Schroedinger solver to compute eigenenergies and modes."""

        comm.barrier()

        num_modes = self.config.schroedinger.num_modes
        energies = []
        wavefunctions = []

        for kpoint_ind, kpoint in enumerate(self.device.kpoints):

            if comm.rank == 0:
                print(
                    f"Processing k-point {kpoint_ind+1} of {self.device.num_kpoints}",
                    flush=True,
                )

            operator, sigma = self._assemble_system_operator(kpoint)

            w, v = sparse.linalg.eigs(
                operator, k=num_modes
            )  # , k=self.config.schroedinger.num_modes)

            # get the correct eigenvalues
            w = 1 / w + sigma

            order = xp.argsort(w.real)
            w = w.real[order]
            v = v[:, order]

            overlap = self._current_overlap
            for j in range(num_modes):
                psi = v[:, j]
                norm_sq = xp.vdot(psi, overlap @ psi)
                norm = xp.sqrt(xp.real(norm_sq))
                if norm > 0:
                    psi = psi / norm
                max_idx = xp.argmax(xp.abs(psi))
                angle = xp.angle(psi[max_idx])
                psi = psi * xp.exp(-1j * angle)
                v[:, j] = psi

            v = self._interior_proj.T @ v

            energies.append(w)
            wavefunctions.append(v)

        self.energies = xp.asarray(energies)
        self.wavefunctions = xp.asarray(wavefunctions)

        if comm.rank == 0 and hasattr(self.config, "output_dir"):
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            xp.save(
                self.config.output_dir / "electron_energies.npy",
                self.energies,
            )
            xp.save(
                self.config.output_dir / "electron_wavefunctions.npy",
                self.wavefunctions,
            )
