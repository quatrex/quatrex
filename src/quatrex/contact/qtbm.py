# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Includes the QTBM contact class."""

import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from mpi4py import MPI

from qttools import NDArray, sparse, xp
from qttools.boundary_conditions import obc
from qttools.comm import comm as quatrex_comm
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.csx_routines import allgather_csx, remove_duplicate_entries
from qttools.datastructures.dcsx import DCSX
from qttools.nevp import NEVP, Beyn, FeastBeyn, Full
from qttools.profiling import Profiler
from qttools.toeplitz.circulant import construct_circulant_cell
from quatrex.bandstructure.contact import contact_band_structure
from quatrex.contact.base import BaseContact
from quatrex.core.config import ContactConfig, NEVPConfig, OBCConfig

profiler = Profiler()


@dataclass
class OBCResult:
    """Data class to hold the results of the contact's OBC calculation.

    Attributes
    ----------
    injection : NDArray
        The injection vectors for the contact at the given k-points and
        energies.
    b_injected : NDArray
        The injection vectors before applying the contact coupling.
    sigma_obc_k : dict
        A dictionary containing the computed self-energy for each
        transverse k-point, indexed by (ky, kz) tuples. Only returned if
        `return_modes_only` is False.
    bloch_k : dict
        A dictionary containing the computed Bloch injection matrices
        for each transverse k-point, indexed by (ky, kz) tuples. Only
        returned if `return_modes_only` is False.
    reflection : NDArray
        The reflection vectors for the contact at the given k-points and
        energies. Only returned if `return_modes_only` is True.
    phi_reflected : NDArray
        The reflected modes for the contact at the given k-points and
        energies. Only returned if `return_modes_only` is True.
    eig_reflected : NDArray
        The reflected eigenvalues for the contact at the given k-points
        and energies. Only returned if `return_modes_only` is True.
    phi_inv_reflected : NDArray
        The pseudoinverse of the reflected modes for the contact at the
        given k-points and energies. Only returned if
        `return_modes_only` is True.

    """

    # These two are always returned.
    injection: NDArray
    b_injected: NDArray

    # These k-dependent quantities are returned when not using low-rank.
    sigma_obc_k: dict[str, NDArray] | None = None
    bloch_k: dict[str, NDArray] | None = None

    # This is returned if we are in the context of low-rank OBCs.
    reflection: NDArray | None = None
    phi_reflected: NDArray | None = None
    eig_reflected: NDArray | None = None
    phi_inv_reflected: NDArray | None = None

    def __getitem__(self, key: int) -> "OBCResult":
        """Allows accessing a single energy index from the OBCResult."""
        if not isinstance(key, int):
            raise TypeError("OBCResult can only be indexed with an integer.")

        # Go through all attributes and index them by the given key if
        # they are not None.
        kwargs = {}
        for field in self.__dataclass_fields__:
            value = getattr(self, field)
            if value is None:
                continue
            if isinstance(value, dict):
                kwargs[field] = {k: v[key] for k, v in value.items()}
            else:
                kwargs[field] = value[key]

        return OBCResult(**kwargs)


class QTBMContact(BaseContact):
    """Class representing a contact for QTBM calculations.

    Parameters
    ----------
    device : BaseDevice
        The device object to which this contact is attached. Contains
        the Hamiltonian, overlap matrices, and atomic structure
        information.
    contact_config : ContactConfig
        The configuration object containing the contact settings such as
        lattice vectors, origin, transport direction, and Fermi level
        information.
    sparsity_pattern : sparse.spmatrix
        The sparsity pattern of the device Hamiltonian, used to identify
        the contact orbitals and their connectivity.

    Attributes
    ----------
    device : BaseDevice
        The device object to which this contact is attached.
    name : str
        The contact identifier.
    transport_direction : int
        Transport direction index (0, 1, or 2).
    unit_cell_orbital_indices : dict
        Dict of orbital indices for each contact cell indexed by (i, j,
        k) tuples.
    origin_key : tuple[int, int, int]
        The key corresponding to the origin cell in the
        unit_cell_orbital_indices.
    transverse_repetition_grid: NDArray
        Number of periodic repetitions in the two transverse directions.
    transport_repetitions : int
        Number of repetitions needed in transport direction for
        convergence.
    orbital_indices : NDArray
        Flattened array of orbital indices for the contact, sorted first
        in transport direction, then in transverse directions.
    fermi_level : float
        Fermi level of the contact in eV.
    mid_gap_energy : float
        Mid-gap energy of the contact in eV.
    conduction_band_edge : float
        Energy of the conduction band edge in eV.
    voltage : float
        Voltage applied to the contact in V.
    temperature : float
        Temperature of the contact in K.
    obc_solver : obc.Spectral
        Configured open boundary condition solver.
    comm : _SubCommunicator | None
        MPI subcommunicator for the contact, used for parallel OBC
        calculations. None if the contact has no local orbital indices on
        the current rank.

    """

    def __init__(
        self,
        device,
        contact_config: ContactConfig,
        sparsity_pattern: sparse.spmatrix,
        row_offsets: NDArray,
    ):
        super().__init__(device, contact_config, sparsity_pattern)

        # TODO: The obc and nevp config should be directly associated with the contact
        # with either a config per contact or a config per contact.
        # This will be simpler when unifying QTBM and SCBA.
        self.obc_solver = self._configure_obc(
            self.device.config.electron.obc,
            self.device.config.compute.nevp,
        )

        self._distribute(row_offsets)

    def _distribute(self, row_offsets: NDArray):
        """Distributes the contact orbital indices across MPI ranks.

        Parameters
        ----------
        row_offsets : NDArray
            The row offsets for each MPI rank, used to determine the local
            orbital indices for the contact on each rank.

        """

        start = row_offsets[quatrex_comm.block.rank]
        end = row_offsets[quatrex_comm.block.rank + 1]

        mask = (self.orbital_indices >= start) & (self.orbital_indices < end)
        self.local_orbital_indices = self.orbital_indices[mask] - start
        self.local_contact_positions = xp.flatnonzero(mask)

        origin_orbital_indices = self.unit_cell_orbital_indices[self.origin_key]
        mask = (origin_orbital_indices >= start) & (origin_orbital_indices < end)
        self.local_origin_orbital_indices = origin_orbital_indices[mask] - start
        self.local_origin_positions = xp.flatnonzero(mask)

        first_layer_orbital_indices = self.first_layer_orbital_indices
        mask = (first_layer_orbital_indices >= start) & (
            first_layer_orbital_indices < end
        )
        self.local_first_layer_orbital_indices = (
            first_layer_orbital_indices[mask] - start
        )
        self.local_first_layer_positions = xp.flatnonzero(mask)

        # build a subcommunicator based on local_orbital_indices
        self.comm = None
        color = 1 if len(self.local_orbital_indices) > 0 else MPI.UNDEFINED
        key = quatrex_comm.block.rank
        comm = quatrex_comm.block._mpi_comm.Split(color, key)
        if comm != MPI.COMM_NULL:
            self.comm = _SubCommunicator(comm, quatrex_comm.block._backend)

            count = len(self.local_orbital_indices)
            counts = np.zeros(self.comm.size, dtype=np.int64)
            self.comm.all_gather(
                np.array(count, dtype=np.int64),
                counts,
                backend="device_mpi",
            )
            self.row_offsets = np.array([0] + list(np.cumsum(counts)), dtype=np.int64)

        # Discover the root rank for the contact comm.
        root_candidate = np.ones((1,), dtype=np.int32) * -1
        if len(self.local_orbital_indices) > 0:
            if self.comm.rank == 0:
                root_candidate[0] = quatrex_comm.block.rank

        root = np.zeros((1,), dtype=np.int32)
        quatrex_comm.block.all_reduce(
            root_candidate, root, op="max", backend="device_mpi"
        )
        self.root_rank = root[0]

    def get_coupling_matrix(
        self,
        matrix: DCSX,
        kpoint: tuple[float, float, float],
    ) -> sparse.csr_matrix:
        """Extracts coupling matrix between device and contact.

        This method constructs the matrix that couples the device region
        to the contact. This correspond to the M10 block in the quatratic eigenvalue problem.

        Parameters
        ----------
        matrix : DCSX
            The matrix (Hamiltonian or overlap) from which to extract
            coupling elements. Should have dimensions
            (n_device_orbitals, n_device_orbitals).

        Returns
        -------
        sparse.csr_matrix
            Sparse matrix representing the coupling between device and
            contact. The matrix has the block structure needed for QTBM
            boundary conditions, with dimensions determined by the
            contact's transverse repetitions.

        """
        if self.comm is None:
            raise RuntimeError(
                "Contact subcommunicator is not initialized.\n"
                "Ensure that the contact has local orbital indices on this rank."
            )

        if matrix.symmetry is not None:
            raise ValueError(
                f"Error in contact {self.name}: "
                "The input matrix must be unsymmetrized (symmetry=None) "
                "for coupling matrix extraction."
            )

        # Slice the matrix to get the coupling elements for the first layer
        # of the contact in the transport direction
        m_origin = matrix.get_tile(
            row_ind=self.local_first_layer_orbital_indices,
        )

        # NOTE: Possible to cache here the offsets in both nnz and
        # shape.
        m_origin = allgather_csx(
            m_origin,
            self.comm,
            axis=0.0,
        )

        # Allgather_csx concatenates rows in rank order. Contact
        # orbitals can be in a different order than the contact cell
        # ordering expected by the OBC solver.
        gathered_positions = self.comm.all_gather_v(
            self.local_first_layer_positions,
            axis=0,
        )
        m_origin = m_origin.get_tile(row_ind=xp.argsort(gathered_positions))

        # Get the coupling matrices for each layer in the transport direction
        m_xx = []
        ny, nz = self.transverse_repetition_grid
        for i in range(1, self.transport_repetitions + 1):
            # Orbitals for the i_th contact layer in transport direction
            i_th_layer_orbital_indices = xp.concatenate(
                [self.unit_cell_orbital_indices[i, j, k] for j, k in xp.ndindex(ny, nz)]
            )
            m_xx.append(
                m_origin.get_tile(col_ind=i_th_layer_orbital_indices).tocsr().T.conj()
            )
        # TODO Implement DCX stacking
        n = m_xx[0].shape[0]
        coupling_matrix = []
        zero = sparse.csr_matrix((n, n), dtype=xp.complex128)
        # Assemble column by column
        for shift in range(self.transport_repetitions):
            layer = m_xx[shift:] + [zero] * shift
            coupling_matrix.append(sparse.vstack(layer, format="csr"))

        coupling_matrix = sparse.hstack(coupling_matrix[::-1], format="csr")

        # TODO: Not reorder here, but where it is used.
        ny, nz = self.transverse_repetition_grid
        origin_num_orbitals = len(self.unit_cell_orbital_indices[self.origin_key])
        indices = xp.concatenate(
            [
                xp.arange(origin_num_orbitals)
                + i * origin_num_orbitals
                + k * origin_num_orbitals * ny * nz
                for i in range(ny * nz)
                for k in range(self.transport_repetitions)
            ],
            dtype=int,
        )[None, :]

        # When getting the coupling matrix (01) for spill over, it is
        # more efficient to have it sorted first in transverse, then in
        # transport The orbital list is then different.
        # TODO: Investigate this.
        return coupling_matrix[indices.T, indices]

    def _construct_contact_matrix(self, UC_matrix: list):
        """Constructs the full contact matrix for the contact at given
        transverse k-points.

        Parameters
        ----------
        UC_matrix : list

        Returns
        -------
        sparse.spmatrix
            The constructed contact matrix in sparse format.

        """

        n = UC_matrix[0].shape[0]
        num_cells = self.transport_repetitions
        zero = sparse.csr_matrix((n, n), dtype=xp.complex128)

        uc_left = [h.conj().T for h in UC_matrix[1:][::-1]]

        # Pad with zeros for the OBCs
        padding = [zero] * (num_cells - 1)
        first_row_blocks = uc_left + UC_matrix + padding

        contact_matrix = []
        for ii in range(num_cells):
            contact_matrix.append(sparse.hstack(first_row_blocks, format="csr"))
            first_row_blocks.insert(0, first_row_blocks.pop())

        contact_matrix = sparse.vstack(contact_matrix, format="csr")

        return contact_matrix

    def _concatenate_eig(self, eig_k: dict, num_energies: int) -> NDArray:
        """Concatenates eigenvectors for different k-points.

        Parameters
        ----------
        eig_k : dict
            A dictionary containing eigenvalues indexed by (k1, k2)
            tuples.
        num_energies : int
            The number of energies for which to compute the total
            eigenvectors.

        Returns
        -------
        NDArray
            The concatenated eigenvectors for all k-points.

        """

        eig = [
            xp.concatenate([eig_k[key][i_E] for key in eig_k.keys()])
            for i_E in range(num_energies)
        ]

        return eig

    def _upscale_pseudo_inverse(self, pseudo_k: dict, num_energies: int) -> NDArray:
        """Upscales injection vectors.

        Parameters
        ----------
        pseudo_k : dict
            A dictionary containing pseudo-inverse vectors indexed by
            (k1, k2) tuples.
        num_energies : int
            The number of energies for which to compute the total
            pseudo-inverse vectors.

        Returns
        -------
        NDArray
            The upscaled and concatenated pseudo-inverse vectors.

        """
        # Upscale the k-space modes Iterate over the wavevector keys
        ny, nz = self.transverse_repetition_grid
        norm = xp.sqrt(ny * nz)

        modes_upscaled = defaultdict(list)
        for key, value in pseudo_k.items():

            assert (
                len(value) == num_energies
            ), "Mismatch in number of energies when upscaling pseudo-inverse vectors."

            # Iterate over the energies in the batch
            for i_E in range(num_energies):

                # Upscale in 2nd direction first
                I_2 = xp.concatenate(
                    [
                        pseudo_k[key][i_E] * xp.exp(-1j * (key[1] * j))
                        for j in range(nz)
                    ],
                    axis=1,
                )

                # Upscale in 1st direction
                I_1 = xp.concatenate(
                    [I_2 * xp.exp(-1j * (key[0] * i)) for i in range(ny)], axis=1
                )

                modes_upscaled[key].append(I_1)

        # Concatenate all the wavevector (transverse)
        modes = [
            xp.concatenate(
                [value[i_E] for value in modes_upscaled.values()],
                axis=0,
            )
            / norm
            for i_E in range(num_energies)
        ]

        return modes

    def _upscale_injection_modes(self, modes_k: dict, num_energies: int) -> NDArray:
        """Upscales injection vectors.

        Parameters
        ----------
        modes_k : dict
            A dictionary containing injection vectors indexed by (k1,
            k2) tuples.
        num_energies : int
            The number of energies for which to compute the total
            injection vectors.

        Returns
        -------
        NDArray
            The upscaled and concatenated injection vectors.

        """
        # Upscale the k-space modes Iterate over the wavevector keys
        ny, nz = self.transverse_repetition_grid
        norm = xp.sqrt(ny * nz)

        modes_upscaled = defaultdict(list)
        for key, value in modes_k.items():

            assert (
                len(value) == num_energies
            ), "Mismatch in number of energies when upscaling injection modes."

            # Iterate over the energies in the batch
            for i_E in range(num_energies):

                # Upscale in 2nd direction first
                I_2 = xp.concatenate(
                    [modes_k[key][i_E] * xp.exp(1j * (key[1] * j)) for j in range(nz)],
                    axis=0,
                )

                # Upscale in 1st direction
                I_1 = xp.concatenate(
                    [I_2 * xp.exp(1j * (key[0] * i)) for i in range(ny)], axis=0
                )

                modes_upscaled[key].append(I_1)

        # Concatenate all the wavevector (transverse)
        modes = [
            xp.concatenate(
                [value[i_E] for value in modes_upscaled.values()],
                axis=1,
            )
            / norm
            for i_E in range(num_energies)
        ]

        return modes

    def _get_contact_blocks(
        self,
        matrix: DCSX,
    ) -> dict[sparse.spmatrix]:
        """Slices the given matrix into a dictionary of submatrices
        corresponding to the unit cell orbital indices.

        Parameters
        ----------
        matrix : DCSX
            The matrix to slice.

        Returns
        -------
        dict
            A dictionary mapping (i, j, k) tuples to the sliced
            submatrices corresponding to the unit cell orbital indices.

        """
        if matrix.symmetry is not None:
            raise ValueError(
                f"Error in contact {self.name}: "
                "The input matrix must be unsymmetrized (symmetry=None) "
                "for contact block extraction."
            )

        m_origin = matrix.get_tile(
            row_ind=self.local_origin_orbital_indices,
        )

        # NOTE: Possible to cache here the offsets in both nnz and
        # shape.
        m_origin = allgather_csx(
            m_origin,
            self.comm,
            axis=0.0,
        )

        # Allgather_csx concatenates rows in rank order. Contact
        # orbitals can be in a different order than the contact cell
        # ordering expected by the OBC solver.
        gathered_positions = self.comm.all_gather_v(
            self.local_origin_positions,
            axis=0,
        )
        m_origin = m_origin.get_tile(row_ind=xp.argsort(gathered_positions))

        m_xx = {}
        grid = (self.transport_repetitions + 1,) + self.transverse_repetition_grid
        for index in np.ndindex(*grid):
            m_xx[index] = m_origin.get_tile(
                col_ind=self.unit_cell_orbital_indices[index]
            ).tocoo()

        return m_xx

    @profiler.profile("Contact: Compute Boundary", level="default")
    def compute_boundary(
        self,
        M: DCSX,
        k_outer: tuple[float, float, float],
        return_modes_only: bool = False,
    ) -> OBCResult | None:
        """Computes OBC for the contact at given k-points and energies.

        Parameters
        ----------
        M : DCSX
            The system matrix from which to extract coupling elements.
            It should have dimensions (n_device_orbitals,
            n_device_orbitals).
        k_outer : tuple[float, float, float]
            The k-point in the transport direction.
        return_modes_only : bool, optional
            Whether to return only the injection and surface modes
            without computing the full self-energy and Bloch matrices.

        Returns
        -------
        ContactOBCResult | None
            An object containing the computed OBC results, including
            injection modes, self-energy, and Bloch modes as applicable.
            Returns None if the contact has no local orbital indices on
            the current rank.

        """
        if self.comm is None:
            return None

        if M.symmetry is not None:
            raise ValueError(
                f"Error in contact {self.name}: "
                "The input matrix M must be unsymmetrized (symmetry=None) "
                "for OBC computation."
            )

        if k_outer[self.transport_direction] != 0:
            raise ValueError(
                f"Error in contact {self.name}: "
                "You can't compute the OBC for a non-zero k-point "
                f"in the transport direction ({self.transport_direction}). "
            )
        # Remove the k-point in the transport direction
        k_outer.pop(self.transport_direction)

        num_energies = 1

        ny, nz = self.transverse_repetition_grid

        m_xx = self._get_contact_blocks(matrix=M)

        # Create the k-space list needed to upscale the self-energy and
        # injection modes in the transverse directions
        k_inner = [
            np.linspace(0, np.pi * 2, n_rep, endpoint=False) + k_outer[i] / n_rep
            for i, n_rep in enumerate(self.transverse_repetition_grid)
        ]

        injection_k = {}
        b_injected_k = {}
        if return_modes_only:
            reflection_k = {}
            phi_reflected_k = {}
            eig_reflected_k = {}
            phi_inv_reflected_k = {}
        else:
            sigma_obc_k = {}
            bloch_k = {}

        for ky, kz in itertools.product(k_inner[0], k_inner[1]):
            # Construct the system matrices for the OBC solver

            reduced_M = []

            for i in range(self.transport_repetitions + 1):
                temp = sparse.csr_matrix(
                    (m_xx[i, 0, 0].shape[0], m_xx[i, 0, 0].shape[1]),
                    dtype=xp.complex128,
                )
                for j, k in np.ndindex(ny, nz):
                    if m_xx[i, j, k].nnz > 0:
                        temp += m_xx[i, j, k] * xp.exp(
                            1j
                            * (
                                (ky) * (j - self.origin_key[1])
                                + (kz) * (k - self.origin_key[2])
                            )
                        )
                reduced_M.append(temp)

            temp = self._construct_contact_matrix(reduced_M).toarray()[xp.newaxis, :, :]
            A_tot = xp.split(temp, 3, axis=2)

            # HACK
            A_tot[1][0, :, :] = (
                A_tot[1][0, :, :] + A_tot[1][0, :, :].conj().T
            ) / 2  # Ensure Hermitian

            if return_modes_only:
                _, b_injected, phi_reflected, eig_reflected, phi_inv_reflected = (
                    self.obc_solver(
                        A_tot,
                        "",
                        return_injected=True,
                        return_modes_only=True,
                    )
                )
                reflection_k[ky, kz] = [
                    -A_tot[0][i] @ b for i, b in enumerate(phi_reflected)
                ]
                phi_reflected_k[ky, kz] = phi_reflected.copy()
                eig_reflected_k[ky, kz] = eig_reflected.copy()
                phi_inv_reflected_k[ky, kz] = phi_inv_reflected.copy()
            else:
                # Solve the OBC for the given ki and kj and store the
                # results in dictionaries
                x_ii, b_injected = self.obc_solver(A_tot, "", return_injected=True)
                sigma_obc_k[ky, kz] = A_tot[0] @ x_ii @ A_tot[2] / (ny * nz)
                bloch_k[ky, kz] = -x_ii @ A_tot[2] / (ny * nz)

            injection_k[ky, kz] = [-A_tot[0][i] @ b for i, b in enumerate(b_injected)]
            b_injected_k[ky, kz] = b_injected

        # Upscale injection and Bloch injection matrices
        injection = self._upscale_injection_modes(injection_k, num_energies)
        b_injected = self._upscale_injection_modes(b_injected_k, num_energies)

        obc_result = OBCResult(injection, b_injected)

        if return_modes_only:
            obc_result.reflection = self._upscale_injection_modes(
                reflection_k, num_energies
            )
            obc_result.phi_reflected = self._upscale_injection_modes(
                phi_reflected_k, num_energies
            )
            obc_result.eig_reflected = self._concatenate_eig(
                eig_reflected_k, num_energies
            )
            obc_result.phi_inv_reflected = self._upscale_pseudo_inverse(
                phi_inv_reflected_k, num_energies
            )

        else:
            obc_result.sigma_obc_k = sigma_obc_k
            obc_result.bloch_k = bloch_k

        return obc_result

    def _configure_obc(
        self,
        obc_config: OBCConfig,
        nevp_config: NEVPConfig,
    ) -> obc.Spectral:
        """Configures the OBC solver.

        Parameters
        ----------
        obc_config : OBCConfig
            Configuration object containing OBC algorithm settings
            including solver type, convergence parameters, and numerical
            options.
        nevp_config : NEVPConfig
            Configuration object containing NEVP solver settings
            including solver type and algorithm-specific parameters.

        Returns
        -------
        obc_solver: obc.Spectral
            Configured spectral OBC solver ready for boundary condition
            calculations.

        """
        if obc_config.algorithm == "sancho-rubio":
            raise NotImplementedError(
                "Sancho-rubio OBC algorithm does not work with QTBM, please use spectral OBC solver."
            )

        if obc_config.algorithm == "spectral":
            nevp = self._configure_nevp(obc_config, nevp_config)
            obc_solver = obc.Spectral(
                nevp=nevp,
                block_sections=self.transport_repetitions,
                min_decay=obc_config.min_decay,
                max_decay=obc_config.max_decay,
                num_ref_iterations=obc_config.num_ref_iterations,
                min_propagation=obc_config.min_propagation,
                residual_tolerance=obc_config.residual_tolerance,
                residual_normalization=obc_config.residual_normalization,
                eta_decay=obc_config.eta_decay,
                warning_threshold=obc_config.warning_threshold,
            )

        else:
            raise NotImplementedError(
                f"OBC algorithm '{obc_config.algorithm}' not implemented."
            )

        return obc_solver

    def _configure_nevp(
        self,
        obc_config: OBCConfig,
        nevp_config: NEVPConfig,
    ) -> NEVP:
        """Configures the Nonlinear Eigenvalue Problem (NEVP) solver.

        Parameters
        ----------
        obc_config : OBCConfig
            Configuration object containing NEVP solver settings
            including solver type and algorithm-specific parameters.
        nevp_config : NEVPConfig
            Configuration object containing NEVP solver settings
            including solver type and algorithm-specific parameters.

        Returns
        -------
        NEVP
            Configured NEVP solver ready for eigenvalue calculations.

        """
        if obc_config.nevp_solver == "beyn":
            return Beyn(
                r_o=obc_config.r_o ** (1 / self.transport_repetitions),
                r_i=obc_config.r_i ** (1 / self.transport_repetitions),
                m_0=obc_config.m_0,
                num_quad_points=obc_config.num_quad_points,
                subspace_factor=obc_config.subspace_factor,
                min_subspace=obc_config.min_subspace,
                num_threads_contour=nevp_config.num_threads_contour,
                eig_compute_location=nevp_config.eig_compute_location,
                project_compute_location=nevp_config.project_compute_location,
                use_qr=nevp_config.use_qr,
                contour_batch_size=nevp_config.contour_batch_size,
                use_pinned_memory=nevp_config.use_pinned_memory,
            )
        if obc_config.nevp_solver == "feast-beyn":
            return FeastBeyn(
                r_o=obc_config.r_o ** (1 / self.transport_repetitions),
                r_i=obc_config.r_i ** (1 / self.transport_repetitions),
                num_quad_points=obc_config.num_quad_points,
                m_0=obc_config.m_0,
                subspace_factor=obc_config.subspace_factor,
                min_subspace=obc_config.min_subspace,
                max_iterations=obc_config.feast_max_iterations,
                min_iterations=obc_config.feast_min_iterations,
                tol=obc_config.feast_tol,
                spurious_tol=obc_config.feast_spurious_tol,
                verbose=obc_config.feast_verbose,
                num_threads_contour=nevp_config.num_threads_contour,
                eig_compute_location=nevp_config.eig_compute_location,
                project_compute_location=nevp_config.project_compute_location,
                use_qr=nevp_config.use_qr,
                use_pinned_memory=nevp_config.use_pinned_memory,
            )
        if obc_config.nevp_solver == "full":
            return Full(
                eig_compute_location=nevp_config.eig_compute_location,
                use_pinned_memory=nevp_config.use_pinned_memory,
                reduce=nevp_config.reduce_sparsity,
            )

        raise NotImplementedError(
            f"NEVP solver '{obc_config.nevp_solver}' not implemented."
        )

    def compute_contact_bandstructure(
        self,
        kpoints_transport: NDArray,
    ) -> NDArray:
        """Computes the band structure for the contact along the
        transport direction.

        Parameters
        ----------
        kpoints_transport : NDArray
            The k-points along the transport direction.

        Returns
        -------
        e_k : NDArray
            The eigenvalues for the contact band structure.

        """
        if self.comm is None:
            raise RuntimeError(
                "Contact subcommunicator is not initialized.\n"
                "Ensure that the contact has local orbital indices on this rank."
            )

        e_k = xp.zeros(
            (
                len(kpoints_transport),
                self.device.kpoints.shape[0],
                len(self.unit_cell_orbital_indices[self.origin_key])
                * self.transport_repetitions
                * np.prod(self.transverse_repetition_grid),
            ),
            dtype=float,
        )

        # TODO: Clean this up and merge functionality with the assembly
        # and the allocation of QTBM.
        # Get full sparsity
        row_ind = [h_r.row_ind for h_r in self.device.hamiltonians.values()]
        col_ind = [h_r.col_ind for h_r in self.device.hamiltonians.values()]

        row_ind = np.concatenate(row_ind)
        col_ind = np.concatenate(col_ind)
        row_ind, col_ind = remove_duplicate_entries(row_ind, col_ind)

        h_k = DCSX.from_indices(
            row_ind=row_ind,
            col_ind=col_ind,
            shape=self.device.hamiltonians[(0, 0, 0)].shape,
            symmetry="hermitian",
            dtype=xp.complex128,
        )

        row_ind = [s_r.row_ind for s_r in self.device.overlap_matrices.values()]
        col_ind = [s_r.col_ind for s_r in self.device.overlap_matrices.values()]

        row_ind = np.concatenate(row_ind)
        col_ind = np.concatenate(col_ind)
        row_ind, col_ind = remove_duplicate_entries(row_ind, col_ind)

        s_k = DCSX.from_indices(
            row_ind=row_ind,
            col_ind=col_ind,
            shape=self.device.overlap_matrices[(0, 0, 0)].shape,
            symmetry="hermitian",
            dtype=xp.complex128,
        )

        for m, kpoint in enumerate(self.device.kpoints):
            h_k.data = 0.0
            s_k.data = 0.0

            for r, h_r in self.device.hamiltonians.items():
                phase = np.exp(2j * np.pi * np.dot(kpoint, r))
                # NOTE: Problem here with the data type if h_r is allocated as real.
                h_k.add_(h_r, prefactor=phase)

            for r, s_r in self.device.overlap_matrices.items():
                phase = np.exp(2j * np.pi * np.dot(kpoint, r))
                s_k.add_(s_r, prefactor=phase)

            h_xx = self._get_contact_blocks(
                matrix=h_k if h_k.symmetry is None else h_k.expand_symmetry(),
            )
            s_xx = self._get_contact_blocks(
                matrix=s_k if s_k.symmetry is None else s_k.expand_symmetry(),
            )

            grid = (self.transport_repetitions + 1,) + self.transverse_repetition_grid

            h_xx_tmp = {}
            s_xx_tmp = {}
            # shuffle keys to to have natural order a,b,c
            for i, j, k in np.ndindex(*grid):
                index = [j, k]
                index.insert(self.transport_direction, i)
                index = tuple(index)
                h_xx_tmp[index] = h_xx[i, j, k].toarray()
                s_xx_tmp[index] = s_xx[i, j, k].toarray()
            h_xx = h_xx_tmp
            s_xx = s_xx_tmp

            phases = tuple(np.exp(2j * np.pi * k) for k in kpoint)
            phases = (
                phases[: self.transport_direction]
                + phases[self.transport_direction + 1 :]
            )

            H_XX = tuple(
                construct_circulant_cell(
                    matrix_dict=h_xx,
                    transport_cell_size=self.transport_repetitions,
                    transport_ind=self.transport_direction,
                    block_index=block_index,
                    sections=self.transverse_repetition_grid,
                    phases=phases,
                    key_assumption="half",
                )
                for block_index in [-1, 0, 1]
            )
            S_XX = tuple(
                construct_circulant_cell(
                    matrix_dict=s_xx,
                    transport_cell_size=self.transport_repetitions,
                    transport_ind=self.transport_direction,
                    block_index=block_index,
                    sections=self.transverse_repetition_grid,
                    phases=phases,
                    key_assumption="half",
                )
                for block_index in [-1, 0, 1]
            )

            e_k[:, m, :] = contact_band_structure(kpoints_transport, H_XX, S_XX)

        return e_k
