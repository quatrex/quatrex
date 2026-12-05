# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Includes the core class for QTBM calculations."""

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
from scipy.sparse import get_index_dtype

from qttools import NDArray, sparse, xp
from qttools.comm import comm
from qttools.datastructures.csx import CSX
from qttools.datastructures.csx_routines import remove_duplicate_entries
from qttools.datastructures.dcsx import DCSX
from qttools.kernels import inplace
from qttools.kernels.linalg.kron import kron_matmul
from qttools.profiling import Profiler
from qttools.profiling.profiler import QTX_PROFILE_LEVEL
from qttools.utils.gpu_utils import free_mempool, get_host
from qttools.utils.memory_utils import print_memory_usage
from qttools.utils.mpi_utils import get_local_slice
from qttools.wave_function_solver import WFSolver, configure_solver
from quatrex.contact.qtbm import OBCResult, QTBMContact
from quatrex.core.config import QuatrexConfig
from quatrex.core.constants import e, h
from quatrex.core.statistics import fermi_dirac
from quatrex.core.transport import TransportSolver
from quatrex.device import QTBMDevice
from quatrex.grid import get_electron_energies

profiler = Profiler()


@dataclass
class Observables:
    """Container for transport observables from QTBM calculations.

    Attributes
    ----------
    electron_ldos : dict, optional
        Orbital-resolved local density of states (LDOS) for each
        contact.
    contact_currents : dict, optional
        QTBMContact current values for each contact pair.
    transmissions : dict, optional
        Transmission coefficients between contact pairs.
    excess_electron_density : NDArray, optional
        Orbital-resolved excess electron density.
    excess_hole_density : NDArray, optional
        Orbital-resolved excess hole density.

    bond_currents : NDArray, optional
        Bond current values for each bond (couple of orbitals) in the device, if full current calculation is enabled.
    """

    electron_ldos: dict[QTBMContact, NDArray] = field(default_factory=dict)
    transmissions: dict[tuple[QTBMContact, QTBMContact], NDArray] = field(
        default_factory=dict
    )
    contact_currents: dict[tuple[QTBMContact, QTBMContact], NDArray] | None = None
    excess_electron_density: NDArray = None
    excess_hole_density: NDArray = None

    bond_currents: NDArray | None = None


class QTBM(TransportSolver):
    """Quantum Transmitting Boundary Method solver.

    Parameters
    ----------
    config : QuatrexConfig
        Configuration object containing calculation parameters, energy
        grid, and numerical settings.
    device : QTBMDevice
        The quantum device object containing Hamiltonian, atomic
        structure, and attached contacts.


    Attributes
    ----------
    device : QTBMDevice
        Reference to the device object.
    observables : Observables
        Container for computed transport observables including
        transmission matrices, density of states, and current
        distributions.
    electron_energies : NDArray
        Full energy grid for the calculation.
    local_energies : NDArray
        Local portion of energy grid for MPI parallelization.

    """

    def __init__(self, config: QuatrexConfig, device: QTBMDevice) -> None:
        """Initializes the QTBM solver."""

        self.device = device

        self.config = config
        self.low_rank_obc = config.qtbm.low_rank_obc

        self.max_batch_size = self.config.qtbm.max_batch_size

        self.observables = Observables()

        # Get the electron energies.
        self.electron_energies = get_electron_energies(config)
        dEp = xp.diff(self.electron_energies, append=self.electron_energies[-1])
        dEn = xp.diff(self.electron_energies, prepend=self.electron_energies[0])
        energy_weights = 0.5 * (dEp + dEn)

        # Get the local slice of the electron energies
        self.local_energies = get_local_slice(self.electron_energies, comm.stack)
        self.local_energy_weights = get_local_slice(energy_weights, comm.stack)

        # Look for all the combinations of contacts
        if self.config.outputs.transmission:
            for contact_in in self.device.contacts:
                for contact_out in self.device.contacts:
                    if contact_in == contact_out:
                        continue

                    # Initialize the observables
                    self.observables.transmissions[contact_in, contact_out] = xp.zeros(
                        (self.device.num_kpoints, self.local_energies.shape[0]),
                        dtype=xp.float64,
                    )

        if self.config.outputs.qtbm_electron_ldos:
            for contact in self.device.contacts:
                self.observables.electron_ldos[contact] = xp.zeros(
                    (
                        self.device.num_kpoints,
                        self.device.num_orbitals,
                        self.local_energies.shape[0],
                    ),
                    dtype=xp.float64,
                )

        bare_system_matrix_view = "upper"
        # Check if we can use real arithmetic for the system matrix
        # and solvers (only possible for reduced method with real
        # Hamiltonian and no k-point shift)
        # if (
        #     not self.device.are_matrices_complex
        #     and self.config.device.kpoint_grid == (1, 1, 1)
        #     and self.config.device.kpoint_shift == (0, 0, 0)
        # ):
        #     if comm.rank == 0:
        #         print(
        #             "REAL SYSTEM MATRIX OPTIMIZATION ENABLED:\n"
        #             "Using real arithmetic for the bare system matrix.",
        #             flush=True,
        #         )
        #         if self.low_rank_obc:
        #             print(
        #                 "Using real arithmetic for the solver.",
        #                 flush=True,
        #             )
        #     bare_system_matrix_dtype = xp.dtype("float64")
        #     bare_system_matrix_property = "symmetric_indefinite"

        # else:
        bare_system_matrix_dtype = xp.dtype("complex128")
        bare_system_matrix_property = "hermitian_indefinite"

        if self.low_rank_obc:
            system_matrix_dtype = bare_system_matrix_dtype
            system_matrix_view = bare_system_matrix_view
            system_matrix_property = bare_system_matrix_property
        else:
            system_matrix_dtype = xp.dtype("complex128")
            system_matrix_view = "full"
            system_matrix_property = "general"

        self.system_matrix_is_real = system_matrix_dtype == xp.dtype("float64")

        self._allocate_bare_system_matrix(bare_system_matrix_dtype)
        if not self.low_rank_obc:
            self._allocate_system_matrix(system_matrix_dtype)

        solver_options = {}
        if self.config.electron.solver.petsc_options is not None:
            solver_options["petsc_options"] = self.config.electron.solver.petsc_options
        if self.config.electron.solver.strumpack_options is not None:
            if "args" in self.config.electron.solver.strumpack_options:
                solver_options["strumpack_args"] = (
                    self.config.electron.solver.strumpack_options.pop("args", None)
                )
            solver_options["strumpack_options"] = (
                self.config.electron.solver.strumpack_options
            )

        self._solver: WFSolver = configure_solver(
            self.config.electron.solver.direct_solver,
            matrix_dtype=system_matrix_dtype,
            matrix_property=system_matrix_property,
            matrix_view=system_matrix_view,
            row_offsets=self.device.row_offsets,
            solver_options=solver_options,
        )

        if self.config.outputs.bond_currents:
            self.observables.bond_currents = xp.zeros(
                (self.bare_system_matrix.nnz,),
                dtype=xp.float64,
            )

        free_mempool()

    @profiler.profile("QTBM: Allocate bare system matrix", level="debug")
    def _allocate_bare_system_matrix(
        self, bare_system_matrix_dtype: type[np.float64] | type[np.complex128]
    ):
        """Allocates the bare system matrix.

        Parameters
        ----------
        bare_system_matrix_dtype : type[np.float64] | type[np.complex128]
            The data type for the bare system matrix, either real or
            complex.

        """
        # Concatenate all indices from the hamiltonians and overlaps
        # into a single array to find unique indices for allocation
        row_ind = []
        col_ind = []

        for operator in [self.device.hamiltonians, self.device.overlap_matrices]:
            for mat in operator.values():
                row_ind.append(mat.row_ind)
                col_ind.append(mat.col_ind)

        nnz = np.sum([len(ind) for ind in row_ind])
        index_type = get_index_dtype(maxval=nnz)
        row_ind = [ind.astype(index_type) for ind in row_ind]
        col_ind = [ind.astype(index_type) for ind in col_ind]

        row_ind = xp.concatenate(row_ind, axis=-1, dtype=index_type)
        col_ind = xp.concatenate(col_ind, axis=-1, dtype=index_type)

        num_rows = self.device.hamiltonians[0, 0, 0].num_rows
        num_cols = self.device.hamiltonians[0, 0, 0].num_cols

        row_ind, col_ind = remove_duplicate_entries(row_ind, col_ind)

        # Allocate system matrix
        index_type = get_index_dtype(maxval=len(row_ind))

        self.bare_system_matrix = DCSX.from_indices(
            row_ind=row_ind.astype(index_type),
            col_ind=col_ind.astype(index_type),
            shape=(num_rows, num_cols),
            symmetry="hermitian",
            allocate=False,
            dtype=bare_system_matrix_dtype,
        )

    # TODO: Investigate performance of the system matrix allocation
    @profiler.profile("QTBM: Allocate system matrix", level="debug")
    def _allocate_system_matrix(
        self, system_matrix_dtype: type[np.float64] | type[np.complex128]
    ):
        """Allocates the system matrix.

        Parameters
        ----------
        system_matrix_dtype : type[np.float64] | type[np.complex128]
            The data type for the system matrix, either real or complex.

        """
        if self.low_rank_obc:
            raise ValueError(
                "Full system matrix allocation is not needed for low-rank OBCs."
            )

        # Concatenate all indices from the hamiltonians, overlaps, and
        # contacts into a single array to find unique indices for
        # allocation
        row_ind = []
        col_ind = []

        for operator in [self.device.hamiltonians, self.device.overlap_matrices]:
            for mat in operator.values():
                _row_ind, _col_ind = mat.expand_sparsity()
                row_ind.append(_row_ind)
                col_ind.append(_col_ind)

        contact_rows = {}
        contact_cols = {}
        for contact in self.device.contacts:
            # (0,1,2) 3x3 matrix ->
            # (0,0,0,1,1,1,2,2,2)
            row_orbs = xp.asarray(contact.local_orbital_indices)
            contact_rows[contact.name] = xp.repeat(
                row_orbs, len(contact.orbital_indices)
            )
            row_ind.append(contact_rows[contact.name])
            # (0,1,2,0,1,2,0,1,2)
            col_orbs = xp.asarray(contact.orbital_indices)
            contact_cols[contact.name] = xp.tile(
                col_orbs, len(contact.local_orbital_indices)
            )
            col_ind.append(contact_cols[contact.name])

        nnz = np.sum([len(ind) for ind in row_ind])
        index_type = get_index_dtype(maxval=nnz)
        row_ind = [ind.astype(index_type) for ind in row_ind]
        col_ind = [ind.astype(index_type) for ind in col_ind]

        row_ind = xp.concatenate(row_ind, axis=-1, dtype=index_type)
        col_ind = xp.concatenate(col_ind, axis=-1, dtype=index_type)

        num_rows = self.device.hamiltonians[0, 0, 0].num_rows
        num_cols = self.device.hamiltonians[0, 0, 0].num_cols

        # Remove duplicate entries
        row_ind, col_ind = remove_duplicate_entries(row_ind, col_ind)

        # Allocate system matrix
        index_type = get_index_dtype(maxval=len(row_ind))

        self.system_matrix = DCSX.from_indices(
            row_ind=row_ind.astype(index_type),
            col_ind=col_ind.astype(index_type),
            shape=(num_rows, num_cols),
            allocate=False,
            dtype=system_matrix_dtype,
        )

        self.sigma_update_indices = {}
        for contact in self.device.contacts:
            if contact.comm is not None:
                self.sigma_update_indices[contact] = (
                    self.system_matrix._get_update_indices(
                        contact_rows[contact.name],
                        contact_cols[contact.name],
                    )
                )

    def _get_obc_result_info(
        self,
        obc_results: dict[QTBMContact, OBCResult],
        energy_ind: int,
    ):
        """Extracts the number of injected and reflected modes for each
        contact at a given energy index.

        Parameters
        ----------
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary mapping each contact to its corresponding OBC
            result containing injection and reflection data. The
            dictionary is empty on ranks without boundary orbitals.
        energy_ind : int
            The energy index for which to extract the information.

        Returns
        -------
        num_injected : np.ndarray
            Array containing the number of injected modes for each
            contact at the given energy index.
        num_reflected : np.ndarray
            Array containing the number of reflected modes for each
            contact at the given energy index.

        """
        local_num_injected = np.zeros(len(self.device.contacts), dtype=np.int32)
        local_num_reflected = np.zeros(len(self.device.contacts), dtype=np.int32)
        for i, contact in enumerate(self.device.contacts):
            if contact in obc_results:
                obc_result = obc_results[contact]
                local_num_injected[i] = obc_result.injection[energy_ind].shape[1]
                if obc_result.reflection is not None:
                    local_num_reflected[i] = obc_result.reflection[energy_ind].shape[1]

        num_injected = np.zeros_like(local_num_injected)
        num_reflected = np.zeros_like(local_num_reflected)
        comm.block.all_reduce(
            local_num_injected, num_injected, op="max", backend="device_mpi"
        )
        comm.block.all_reduce(
            local_num_reflected, num_reflected, op="max", backend="device_mpi"
        )

        return num_injected, num_reflected

    @profiler.profile("QTBM: Assemble RHS", level="default", comm=comm.block)
    def _assemble_rhs(
        self,
        obc_results: dict[QTBMContact, OBCResult],
        energy_ind: int,
    ) -> NDArray:
        """Assembles the right-hand side vector for the linear system.

        Parameters
        ----------
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary of OBC results for each contact, containing
            injection and reflection data.
        energy_ind : int
            Index of the current energy being processed.

        Returns
        -------
        rhs : NDArray
            The assembled right-hand side vector for the linear system.

        """
        num_injected, num_reflected = self._get_obc_result_info(obc_results, energy_ind)

        total_num_injected = num_injected.sum()

        if total_num_injected == 0:
            # This means we will be skipping the energy point.
            return xp.zeros(
                (self.device.num_orbitals, 0), dtype=xp.complex128, order="F"
            )

        rhs = xp.zeros(
            (
                (
                    self.device.row_offsets[comm.block.rank + 1]
                    - self.device.row_offsets[comm.block.rank]
                ),
                total_num_injected + num_reflected.sum(),
            ),
            dtype=xp.complex128,
            order="F",
        )

        if len(obc_results) != 0:
            offsets_injected = np.hstack((0, np.cumsum(num_injected)))
            offsets_reflected = total_num_injected + np.hstack(
                (0, np.cumsum(num_reflected))
            )

            # Add the injection vector in the contact elements of the rhs
            for i, contact in enumerate(self.device.contacts):
                if contact in obc_results:
                    if contact.comm is None:
                        raise RuntimeError(
                            "Contact subcommunicator is not initialized.\n"
                            "Ensure that the contact has local orbital indices on this rank."
                        )

                    obc_result = obc_results[contact]

                    local_injection = obc_result.injection[energy_ind][
                        contact.local_contact_positions, :
                    ]

                    rhs[
                        contact.local_orbital_indices,
                        offsets_injected[i] : offsets_injected[i + 1],
                    ] = local_injection
                    if self.low_rank_obc:

                        local_reflection = obc_result.reflection[energy_ind][
                            contact.local_contact_positions, :
                        ]

                        # Add the reflections.
                        rhs[
                            contact.local_orbital_indices,
                            offsets_reflected[i] : offsets_reflected[i + 1],
                        ] = local_reflection

            rhs = xp.asfortranarray(rhs)

        # If system matrix is real, convert the RHS to real with twice
        # the number of columns
        if self.system_matrix_is_real:
            rhs = xp.ascontiguousarray(rhs)
            rhs = rhs.view(np.float64)
            rhs = xp.asfortranarray(rhs)

        return rhs

    def _add_sigma_to_system_matrix(
        self,
        obc_results: dict[QTBMContact, OBCResult],
        energy_ind: int,
    ) -> None:
        """Adds the contribution of a contact self-energy to the system
        matrix for a given contact.

        Parameters
        ----------
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary of OBC results for each contact.
        energy_ind : int
            Index of the current energy being processed.

        """

        for contact, obc_result in obc_results.items():
            for k_t, sigma in obc_result.sigma_obc_k.items():
                if len(self.sigma_update_indices[contact]) > 0:
                    inplace.scatter_add_scaled_obc(
                        self.system_matrix.data,
                        sigma[energy_ind, :, :],
                        self.sigma_update_indices[contact],
                        contact.local_contact_positions,
                        k_t,
                        contact.transverse_repetition_grid,
                        -1.0,
                    )

    def _add_quantity_to_bare(
        self,
        matrices: dict[tuple[int, int, int], DCSX],
        kpoint: tuple[float, float, float],
        prefactor=1.0,
    ) -> None:
        """Adds a quantity (Hamiltonian or overlap) to the bare system
        matrix for a given k-point.

        Parameters
        ----------
        bare_system_matrix : DCSX
            The bare system matrix to which the quantity will be added.
        matrices : dict[tuple[int, int, int], DCSX]
            Dictionary of matrices (Hamiltonian or overlap) indexed by
            lattice vector indices.
        kpoint : tuple[float, float, float]
            The k-point for which the quantity is being added.
        prefactor : float, optional
            A prefactor to scale the quantity being added. Default is
            1.0.

        """
        for r, m_r in matrices.items():
            # NOTE: Any symmetry test is a bit difficult since the added
            # up matrix can be symmetric while the individual matrices
            # are not.

            if self.bare_system_matrix.dtype == xp.float64:
                if m_r.dtype != xp.float64:
                    raise ValueError(
                        "Real system matrix optimization is enabled, but the "
                        "matrix being added is complex."
                    )
                if np.imag(prefactor) != 0.0:
                    raise ValueError(
                        "Real system matrix optimization is enabled, but the "
                        "prefactor is complex."
                    )
                _prefactor = np.float64(
                    np.cos(2 * np.pi * np.dot(kpoint, r)) * prefactor
                )
            else:
                _prefactor = np.complex128(
                    np.exp(2j * np.pi * np.dot(kpoint, r)) * prefactor
                )

            self.bare_system_matrix.add_(
                m_r,
                prefactor=_prefactor,
            )

    @profiler.profile("QTBM: Assemble system matrix", level="default", comm=comm.block)
    def _assemble_bare_system_matrix(
        self,
        kpoint: tuple[float, float, float],
        energy: float,
    ) -> None:
        """Assembles the bare system matrix for a given k-point and
        energy index.

        Parameters
        ----------
        kpoint : tuple[float, float, float]
            The k-point for which the system matrix is being
            constructed.
        energy : float
            The energy value for which to construct the system matrix.

        """
        self.bare_system_matrix.data[:] = 0

        # First add the potential to simplify the assembly since we
        # inplace assemble.
        # TODO: Simplify this when there is identity overlap matrix
        # E * S
        self._add_quantity_to_bare(
            self.device.overlap_matrices,
            kpoint,
        )
        # NOTE: This is done to not add the overlap matrix thrice.
        overlap_data = self.bare_system_matrix.data.copy()
        full_data = energy * overlap_data

        # -0.5 * V @ S
        local_potential = self.device.potential[
            self.device.row_offsets[comm.block.rank] : self.device.row_offsets[
                comm.block.rank + 1
            ]
        ]
        self.bare_system_matrix.multiply_(-0.5 * local_potential[:, xp.newaxis])
        full_data += self.bare_system_matrix.data
        self.bare_system_matrix.data = overlap_data

        # -0.5 * S @ V
        self.bare_system_matrix.multiply_(-0.5 * self.device.potential)
        self.bare_system_matrix.data += full_data

        # Add the Hamiltonian
        # -H
        self._add_quantity_to_bare(
            self.device.hamiltonians,
            kpoint,
            prefactor=-1.0,
        )

    def _assemble_pseudo_inverse(
        self,
        obc_results: dict[QTBMContact, OBCResult],
        offsets_reflected: NDArray,
        energy_ind: int,
        shape: tuple,
    ) -> sparse.csr_matrix:
        """Constructs the sparse device-size pseudo-inverse.

        Parameters
        ----------
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary of OBC results for each contact.
        offsets_reflected : NDArray
            Array of offsets for the reflected modes.
        energy_ind : int
            Index of the current energy being processed.
        shape : tuple
            Shape of the resulting sparse matrix.

        Returns
        -------
        sparse.csr_matrix
            The sparse transposed vector.

        """

        phi_inv_reflected = {}
        for contact in self.device.contacts:
            _shape = np.empty((2,), dtype=np.int64)

            if comm.block.rank == contact.root_rank:
                _shape[:] = obc_results[contact].phi_inv_reflected[energy_ind].shape

            comm.block.bcast(_shape, root=contact.root_rank, backend="device_mpi")

            out = xp.empty(_shape, dtype=xp.complex128)
            if comm.block.rank == contact.root_rank:
                out[:] = obc_results[contact].phi_inv_reflected[energy_ind]

            comm.block.bcast(out, root=contact.root_rank)

            phi_inv_reflected[contact.name] = out

        # TODO: Refactor this part of the code since I do not understand
        # what is going on here.
        data = xp.concatenate(
            [
                phi_inv_reflected[contact.name].flatten()
                for contact in self.device.contacts
            ],
        )

        rows = xp.concatenate(
            [
                xp.repeat(
                    xp.arange(start, stop),
                    phi_inv_reflected[contact.name].shape[1],
                )
                for start, stop, contact in zip(
                    offsets_reflected[:-1],
                    offsets_reflected[1:],
                    self.device.contacts,
                )
            ]
        )

        cols = xp.concatenate(
            [
                xp.tile(
                    xp.asarray(contact.orbital_indices),
                    phi_inv_reflected[contact.name].shape[0],
                )
                for contact in self.device.contacts
            ]
        )

        return sparse.csr_matrix((data, (rows, cols)), shape=shape, dtype=xp.complex128)

    def _recover_full_rank_wavefunction(
        self,
        phi: NDArray,
        obc_results: dict[QTBMContact, OBCResult],
        energy_ind: int,
    ) -> NDArray:
        """Recovers the full-rank wavefunction from the low-rank solution.

        Parameters
        ----------
        phi : NDArray
            The low-rank wavefunction solution obtained from solving the
            linear system with the reduced method.
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary of OBC results for each contact, containing
            injection and reflection data.
        energy_ind : int
            Index of the current energy being processed.

        Returns
        -------
        NDArray
            The recovered full-rank-equivalent wavefunction solution.

        """
        with profiler.profile_range(
            "QTBM: Recover full-rank wavefunction", level="default", comm=comm.block
        ):

            num_injected, num_reflected = self._get_obc_result_info(
                obc_results, energy_ind
            )

            total_num_injected = num_injected.sum()
            offsets_reflected = np.hstack((0, np.cumsum(num_reflected)))

            # Apply the correction to the injected modes
            # according to the reduced method

            # Generate the device-sized pseudo-inverse
            phi_inv_tot = self._assemble_pseudo_inverse(
                obc_results,
                offsets_reflected,
                energy_ind,
                shape=(num_reflected.sum(), self.device.num_orbitals),
            )

            eig_reflected = {}
            for contact in self.device.contacts:
                _shape = np.empty((1,), dtype=np.int64)

                if comm.block.rank == contact.root_rank:
                    _shape[:] = obc_results[contact].eig_reflected[energy_ind].shape

                comm.block.bcast(_shape, root=contact.root_rank, backend="device_mpi")

                out = xp.empty(_shape, dtype=xp.complex128)

                if comm.block.rank == contact.root_rank:
                    out[:] = obc_results[contact].eig_reflected[energy_ind]

                comm.block.bcast(out, root=contact.root_rank)

                eig_reflected[contact.name] = out

            eig_tot = xp.concatenate(
                [eig_reflected[contact.name] for contact in self.device.contacts]
            )

            if self.system_matrix_is_real:
                phi = xp.ascontiguousarray(phi)
                phi = phi.view(xp.complex128)
                phi = xp.asfortranarray(phi)

            # NOTE: xp.split returns views, so this does not copy the data.
            phi_injected, phi_reflected = xp.split(phi, [total_num_injected], axis=1)

            all_reflected = comm.block.all_gather_v(phi_reflected, axis=0)
            all_injected = comm.block.all_gather_v(phi_injected, axis=0)

            phi_injected += phi_reflected @ xp.linalg.solve(
                xp.diag(eig_tot) - phi_inv_tot @ all_reflected,
                phi_inv_tot @ all_injected,
            )

            return phi_injected

    @staticmethod
    def _spmm(matrix: DCSX | CSX, rhs: NDArray) -> NDArray:
        """Computes sparse-dense product ``matrix @ rhs`` for complex ``rhs``.

        Handles real (``xp.float64``) sparse matrices by viewing the
        complex right-hand side as a real matrix with twice as many
        columns.

        Parameters
        ----------
        matrix : DCSX | CSX
            Unsymmetrized sparse matrix of dtype ``complex128`` or
            ``float64``.
        rhs : NDArray
            Complex dense matrix of shape ``(matrix.num_cols, num_modes)``.

        Returns
        -------
        NDArray
            Complex dense result of shape ``(matrix.num_rows, num_modes)``.

        """
        if matrix.dtype == xp.complex128:
            return matrix @ rhs
        if matrix.dtype == xp.float64:
            tmp = xp.ascontiguousarray(rhs).view(xp.float64)
            tmp = xp.asfortranarray(tmp)
            out = matrix @ tmp
            out = xp.ascontiguousarray(out).view(xp.complex128)
            return xp.asfortranarray(out)
        raise ValueError(f"Unsupported matrix dtype: {matrix.dtype}")

    def _get_injection_slices(
        self,
        obc_results: dict[QTBMContact, OBCResult],
        local_energy_ind: int,
    ) -> dict[QTBMContact, slice]:
        """Returns column slices of ``phi`` corresponding to each contact's
        injected modes.

        Parameters
        ----------
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary mapping each contact to its corresponding OBC
            result.
        local_energy_ind : int
            Energy index in the local energy batch.

        Returns
        -------
        dict[QTBMContact, slice]
            Mapping from each device contact to its injection column slice.

        """
        num_injected, _ = self._get_obc_result_info(obc_results, local_energy_ind)
        offsets_injected = np.hstack((0, np.cumsum(num_injected)))
        return {
            contact: slice(offsets_injected[i], offsets_injected[i + 1])
            for i, contact in enumerate(self.device.contacts)
        }

    def _compute_contact_wavefunction(
        self,
        contact: QTBMContact,
        obc_result: OBCResult,
        phi_contact: NDArray,
        injection_slice: slice,
    ) -> NDArray:
        """Computes the wavefunction in the first contact layer outside the
        device.

        Parameters
        ----------
        contact : QTBMContact
            The contact for which to compute the boundary wavefunction.
        obc_result : OBCResult
            Single-energy OBC result for ``contact``.
        phi_contact : NDArray
            Device wavefunction evaluated on ``contact.orbital_indices``,
            with shape ``(len(contact.orbital_indices), num_modes)``.
        injection_slice : slice
            Column slice corresponding to modes injected from ``contact``.

        Returns
        -------
        NDArray
            Wavefunction in the first contact layer outside the device,
            with shape ``(len(contact.orbital_indices), num_modes)``.

        """
        phi_cont = xp.zeros(
            (contact.orbital_indices.shape[0], phi_contact.shape[1]),
            dtype=xp.complex128,
        )
        phi_cont[:, injection_slice] = obc_result.b_injected

        if self.low_rank_obc:
            phi_cont += obc_result.phi_reflected @ (
                xp.diag(1 / obc_result.eig_reflected)
                @ (obc_result.phi_inv_reflected @ phi_contact)
            )
        else:
            ny, nz = contact.transverse_repetition_grid
            indices_y = -xp.arange(ny)[:, None] + xp.arange(ny)[None, :]
            indices_z = -xp.arange(nz)[:, None] + xp.arange(nz)[None, :]

            indices_y = xp.kron(indices_y, xp.ones((nz, nz)))
            indices_z = xp.tile(indices_z, (ny, ny))

            # This upscales the block matrix if the contact has
            # periodicity in the transverse directions.
            for key, value in obc_result.bloch_k.items():
                phi_cont += kron_matmul(
                    xp.exp(-1j * key[0] * indices_y - 1j * key[1] * indices_z),
                    value,
                    phi_contact,
                )

        return phi_cont

    def _check_spillover_error(
        self,
        phi: NDArray,
        local_energy_ind: int,
        obc_results: dict[QTBMContact, OBCResult],
        kpoint: NDArray | tuple[float, float, float],
        kpoint_ind: int,
        energy: float,
    ) -> dict[QTBMContact, float]:
        r"""Checks the relative boundary spill-over residual for each contact.

        Reassembles the bare system matrix if needed (when
        ``not self.low_rank_obc``) and evaluates the open-boundary
        Schrödinger residual on each contact's boundary orbitals:

        $$
        \varepsilon_{\text{rel}} =
        \frac{\lVert (M \psi)_c + M_{01} \psi_{\text{cont}} \rVert_F}
             {\max(\lVert (M \psi)_c \rVert_F, \lVert M_{01} \psi_{\text{cont}} \rVert_F)}
        $$

        Reductions are performed per contact over ``contact.comm``, and a
        ``RuntimeWarning`` is emitted on ``contact.comm.rank == 0`` whenever
        the relative error exceeds ``self.config.qtbm.spillover_error_threshold``.

        Parameters
        ----------
        phi : NDArray
            Local rows of the wavefunction solution matrix.
        local_energy_ind : int
            Energy index in the local energy batch.
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary of OBC results for contacts present on this rank.
        kpoint : NDArray | tuple[float, float, float]
            The k-point for the current calculation.
        kpoint_ind : int
            Index of the current k-point.
        energy : float
            Energy value (in eV) of the current point.

        Returns
        -------
        dict[QTBMContact, float]
            Relative spill-over error for each contact present on this rank.

        """
        with profiler.profile_range(
            "QTBM: Check spillover error", level="debug", comm=comm.block
        ):
            if not self.low_rank_obc:
                self.bare_system_matrix.allocate_data()
                self._assemble_bare_system_matrix(kpoint, energy)

            bare_system_matrix = self.bare_system_matrix.expand_symmetry()
            self.bare_system_matrix.free_data()

            injection_slices = self._get_injection_slices(obc_results, local_energy_ind)
            energy_obc_results = {
                contact: obc_result[local_energy_ind]
                for contact, obc_result in obc_results.items()
            }

            phi_full = comm.block.all_gather_v(phi, axis=0)
            threshold = self.config.qtbm.spillover_error_threshold

            spillover_errors: dict[QTBMContact, float] = {}
            for contact, obc_result in energy_obc_results.items():
                m_contact_local = bare_system_matrix.get_tile(
                    row_ind=contact.local_orbital_indices,
                )
                m_phi_local = self._spmm(m_contact_local, phi_full)

                phi_cont = self._compute_contact_wavefunction(
                    contact=contact,
                    obc_result=obc_result,
                    phi_contact=phi_full[contact.orbital_indices, :],
                    injection_slice=injection_slices[contact],
                )
                spillover_full = (
                    contact.get_coupling_matrix(
                        matrix=bare_system_matrix,
                        kpoint=kpoint,
                    )
                    @ phi_cont
                )
                spillover_local = spillover_full[contact.local_contact_positions, :]

                residual_local = m_phi_local + spillover_local

                local_norms_sq = xp.array(
                    [
                        xp.sum(xp.abs(residual_local) ** 2),
                        xp.sum(xp.abs(m_phi_local) ** 2),
                        xp.sum(xp.abs(spillover_local) ** 2),
                    ],
                    dtype=xp.float64,
                )
                global_norms_sq = xp.zeros_like(local_norms_sq)
                contact.comm.all_reduce(local_norms_sq, global_norms_sq, op="sum")

                abs_error = xp.sqrt(global_norms_sq[0])
                denom = xp.sqrt(xp.maximum(global_norms_sq[1], global_norms_sq[2]))
                rel_error = float(abs_error / denom) if denom > 0 else 0.0
                spillover_errors[contact] = rel_error

                if contact.comm.rank == 0 and rel_error > threshold:
                    warnings.warn(
                        f"High spill-over relative error for contact '{contact.name}' "
                        f"at k-point {kpoint_ind}, energy {float(energy):.6g} eV: "
                        f"{rel_error:.3e} (threshold: {threshold:.3e}).",
                        RuntimeWarning,
                    )

            return spillover_errors

    def _compute_transmissions(
        self,
        phi: NDArray,
        injection_slices: dict,
        global_energy_ind: int,
        obc_results: dict[QTBMContact, OBCResult],
        kpoint_ind: int,
    ):
        """Computes transmission coefficients.

        Parameters
        ----------
        phi : NDArray
            Wavefunction solution matrix. Each column represents a
            wavefunction for a specific injection mode.
        injection_slices : dict
            Dictionary of slices for each contact where each slice
            corresponds to the contact's injection modes.
        global_energy_ind : int
            Energy index in the global energy array for storing results.
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary of OBC results for each contact, containing
            injection and reflection data.
        kpoint_ind : int
            Index of the current k-point being processed.

        """

        if len(self.observables.transmissions) == 0:
            raise ValueError(
                "No transmission observables are configured. "
                "Please enable transmission calculations in the config."
            )

        for (
            contact_in,
            contact_out,
        ), transmission in self.observables.transmissions.items():

            out = xp.zeros((1,), dtype=xp.float64)

            if len(contact_out.local_orbital_indices) > 0:

                # Get the all the wavefunctions injected from contact 1 and
                # extract the elements inside contact 2

                # Wavefunctions injected from contact_in and evaluated at contact_out
                phi_nt = phi[
                    contact_out.local_orbital_indices, injection_slices[contact_in]
                ]
                phi_nt = contact_out.comm.all_gather_v(phi_nt, axis=0)
                contact_positions = contact_out.comm.all_gather_v(
                    contact_out.local_contact_positions,
                    axis=0,
                )
                phi_nt = phi_nt[xp.argsort(contact_positions)]

                # Compute the transmission
                if phi_nt.size != 0:
                    obc_result = obc_results[contact_out]
                    if self.low_rank_obc:
                        S_P = obc_result.reflection @ (
                            xp.diag(1 / obc_result.eig_reflected)
                            @ (obc_result.phi_inv_reflected @ phi_nt)
                        )

                    else:
                        S_P = xp.zeros_like(phi_nt)
                        # This upscales the self-energy if the contact
                        # has periodicity in the transverse directions
                        ny, nz = contact_out.transverse_repetition_grid
                        indices_y = -xp.arange(ny)[:, None] + xp.arange(ny)[None, :]
                        indices_z = -xp.arange(nz)[:, None] + xp.arange(nz)[None, :]

                        indices_y = xp.kron(indices_y, xp.ones((nz, nz)))
                        indices_z = xp.tile(indices_z, (ny, ny))

                        for (ky, kz), sigma in obc_result.sigma_obc_k.items():
                            S_P += kron_matmul(
                                xp.exp(-1j * ky * indices_y - 1j * kz * indices_z),
                                sigma,
                                phi_nt,
                            )

                    out[:] = xp.trace(-2 * xp.imag(phi_nt.T.conj() @ S_P))

            comm.block.bcast(out, root=contact_out.root_rank)
            transmission[kpoint_ind, global_energy_ind] = out[0]

    def _update_bond_currents(
        self,
        phi: NDArray,
        injection_slices: dict,
        global_energy_ind: int,
        kpoint: tuple[float, float, float],
    ):
        """Updates the upper-triangular bond currents observable.

        Parameters
        ----------
        phi : NDArray
            Wavefunction solution matrix. Each column represents a
            wavefunction for a specific injection mode.
        injection_slices : dict
            Dictionary of slices for each contact where each slice
            corresponds to the contact's injection modes.
        global_energy_ind : int
            Energy index in the local energy array for storing results.
        kpoint : tuple[float, float, float]
            The local k-point value for the current calculation.

        """
        energy = self.local_energies[global_energy_ind]
        was_none = not self.bare_system_matrix.is_allocated
        if was_none:
            self.bare_system_matrix.allocate_data()
            self._assemble_bare_system_matrix(energy=energy, kpoint=kpoint)

        phi = comm.block.all_gather_v(phi, axis=0)
        bare_coo = self.bare_system_matrix.tocoo()
        row_offset = int(self.device.row_offsets[comm.block.rank])

        for contact in self.device.contacts:
            mu = contact.fermi_level - contact.voltage
            # Factor: 2 (spin) * 2 (from 2*Im) * w_E (trapezoid) * (e /
            # h) / N_k * f(E - mu)
            alpha = (
                4
                * self.local_energy_weights[global_energy_ind]
                * (e / h)
                / self.device.num_kpoints
                * fermi_dirac(
                    energy - mu,
                    contact.temperature,
                )
            ).item()

            input_phi = phi[:, injection_slices[contact]]
            inplace.add_bond_resolved_current(
                self.observables.bond_currents,
                bare_coo,
                input_phi,
                row_offset,
                alpha,
            )

        if was_none:
            self.bare_system_matrix.free_data()

    def _compute_ldos(
        self,
        phi: NDArray,
        injection_slices: dict,
        global_energy_ind: int,
        obc_results: dict[QTBMContact, OBCResult],
        kpoint: tuple[float, float, float],
        kpoint_ind: int,
    ):
        r"""Computes density of states.

        Parameters
        ----------
        phi : NDArray
            Wavefunction solution matrix. Each column represents a
            wavefunction for a specific injection mode.
        injection_slices : dict
            Dictionary of slices for each contact where each slice
            corresponds to the contact's injection modes.
        global_energy_ind : int
            Energy index in the global energy array for storing results.
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary of OBC results for each contact, containing
            injection and reflection data.
        kpoint : tuple[float, float, float]
            The local k-point value for the current calculation.
        kpoint_ind : int
            Index of the current k-point being processed.

        """
        if len(self.observables.electron_ldos) == 0:
            raise ValueError(
                "No LDOS observables are configured. "
                "Please enable LDOS calculations in the config."
            )

        # NOTE: We use here the bare system matrix as a proxy for the
        # overlap matrix since it constructed already in the correct
        # way.
        # NOTE: I believe that assembling the overlap for a k-point is
        # faster than doing them SPMM for every r-point as done
        # previously, but this is not benchmarked yet. Reasoning is that
        # we need to unsymmetrize.
        # Doing every r-point is currently hard to bring back since the
        # unsymmetrization logic is not trivial since k-points are
        # symmetric, but not r-point matrices.
        self.bare_system_matrix.allocate_data()
        self.bare_system_matrix.data = 0.0
        self._add_quantity_to_bare(
            self.device.overlap_matrices,
            kpoint,
        )

        overlap_matrix = self.bare_system_matrix.expand_symmetry()
        self.bare_system_matrix.free_data()

        # Compute the DOS
        # diag(phi^H @ S @ phi)
        # S @ phi needs to consider that
        # the overlap matrices are infinite

        # TODO: correctly do distributed SPMM
        # For now allgather it.
        phi = comm.block.all_gather_v(phi, axis=0)

        phi_ortho = self._spmm(overlap_matrix, phi)

        # Account for the spill over from the contacts
        # i.e. since it assumed that matrices are infinite.

        for contact, obc_result in obc_results.items():
            orbital_indices = contact.orbital_indices
            local_orbital_indices = contact.local_orbital_indices

            phi_cont = self._compute_contact_wavefunction(
                contact=contact,
                obc_result=obc_result,
                phi_contact=phi[orbital_indices, :],
                injection_slice=injection_slices[contact],
            )

            # Add the spill over from the overlap
            spillover = (
                contact.get_coupling_matrix(
                    matrix=overlap_matrix,
                    kpoint=kpoint,
                )
                @ phi_cont
            )
            phi_ortho[local_orbital_indices, :] += spillover[
                contact.local_contact_positions, :
            ]

        # Conjugate of the orthogonalized wavefunction
        xp.conjugate(phi_ortho, out=phi_ortho)

        # Compute the DOS for every injected wavefunction
        for contact in self.device.contacts:

            injection_segment = injection_slices[contact]

            # Get the wavefunctions of the contact
            phi_c = phi[:, injection_segment]
            phi_c = phi_c[
                self.device.row_offsets[comm.block.rank] : self.device.row_offsets[
                    comm.block.rank + 1
                ],
                :,
            ]

            # Get the "orthogonalized" wavefunction of the contact
            phi_c_ortho = phi_ortho[:, injection_segment]

            if phi_c.size != 0:
                tmp = xp.real(xp.sum(phi_c * phi_c_ortho, axis=1) / (2 * xp.pi))

                tmp = comm.block.all_gather_v(tmp, axis=0)

                self.observables.electron_ldos[contact][
                    kpoint_ind, :, global_energy_ind
                ] = tmp

        self.bare_system_matrix.free_data()

    def _compute_observables(
        self,
        phi: NDArray,
        local_energy_ind: int,
        global_energy_ind: int,
        obc_results: dict[QTBMContact, OBCResult],
        kpoint: tuple[float, float, float],
        kpoint_ind: int,
    ):
        r"""Computes transport observables.

        Calculates transmission coefficients, density of states, and
        current distributions from the QTBM wavefunctions. This method
        processes the solution at a single energy point and updates the
        observable arrays.

        Parameters
        ----------
        phi : NDArray
            Wavefunction solution matrix. Each column represents a
            wavefunction for a specific injection mode.
        local_energy_ind : int
            Energy index in the local energy array.
        global_energy_ind : int
            Energy index in the global energy array for storing results.
        obc_results : dict[QTBMContact, OBCResult]
            Dictionary mapping each contact to its corresponding OBC
            result containing injection and reflection data.
        kpoint : float
            The local k-point value for the current calculation.
        kpoint_ind : int
            Index of the current k-point being processed.

        """
        with profiler.profile_range(
            "QTBM: Compute observables", level="default", comm=comm.block
        ):
            injection_slices = self._get_injection_slices(obc_results, local_energy_ind)

            energy_obc_results = {
                contact: obc_result[local_energy_ind]
                for contact, obc_result in obc_results.items()
            }

            # Compute transmissions for all the possible contact couples
            if self.config.outputs.transmission:
                self._compute_transmissions(
                    phi,
                    injection_slices,
                    global_energy_ind,
                    energy_obc_results,
                    kpoint_ind,
                )

            # Compute the DOS
            if self.config.outputs.qtbm_electron_ldos:
                self._compute_ldos(
                    phi,
                    injection_slices,
                    global_energy_ind,
                    energy_obc_results,
                    kpoint,
                    kpoint_ind,
                )

            if self.config.outputs.bond_currents:
                # Compute the bond currents
                self._update_bond_currents(
                    phi,
                    injection_slices,
                    global_energy_ind,
                    kpoint,
                )

    def _compute_current(self):
        """Computes the electron current from the transmission data."""

        if len(self.observables.transmissions) == 0:
            raise ValueError(
                "Transmission data has not been computed. "
                "Please run the QTBM calculation with transmission output enabled."
            )

        contact_currents = {}

        # Compute the current from all the k dependent transmissions
        for (
            contact_in,
            contact_out,
        ), transmission in self.observables.transmissions.items():
            mu_in = contact_in.fermi_level - contact_in.voltage
            mu_out = contact_out.fermi_level - contact_out.voltage
            prefactor = fermi_dirac(
                self.electron_energies - mu_in,
                contact_in.temperature,
            ) - fermi_dirac(
                self.electron_energies - mu_out,
                contact_out.temperature,
            )

            contact_currents[contact_in, contact_out] = -(
                xp.sum(
                    xp.trapezoid(
                        prefactor * transmission,
                        self.electron_energies,
                        axis=1,
                    )
                )
                / self.device.num_kpoints
                * (2 * e / h)
            )

        return contact_currents

    def _write_outputs(self):
        """Writes the computed observables to output files."""
        output_dir = self.config.output_dir

        if comm.rank == 0:
            os.makedirs(output_dir, exist_ok=True)

            if self.config.outputs.transmission:
                for (
                    contact_in,
                    contact_out,
                ), transmission in self.observables.transmissions.items():
                    label = f"{contact_in.name[0]}{contact_out.name[0]}"
                    np.save(
                        f"{output_dir}/transmission_{label}.npy",
                        transmission,
                    )

            if self.config.outputs.contact_current:
                for (
                    contact_in,
                    contact_out,
                ), contact_current in self.observables.contact_currents.items():
                    label = f"{contact_in.name[0]}{contact_out.name[0]}"
                    np.save(
                        f"{output_dir}/current_{label}.npy",
                        contact_current,
                    )

            if self.config.electron.solver.order == "nested_dissection":
                offsets = self.device.original_orbital_offsets
            else:
                offsets = self.device.orbital_offsets

            if self.config.outputs.qtbm_electron_ldos:
                for contact, ldos in self.observables.electron_ldos.items():
                    if self.config.electron.solver.order == "nested_dissection":
                        ldos = ldos[:, self.device.nd_result.orbital_inv]

                    np.save(
                        f"{output_dir}/dos_{contact.name[0]}.npy",
                        (
                            xp.add.reduceat(
                                ldos,
                                offsets[:-1],
                                axis=1,
                            )
                            if self.config.qtbm.atom_resolved_outputs
                            else ldos
                        ),
                    )

            if self.config.outputs.excess_electron_density:
                if self.config.electron.solver.order == "nested_dissection":
                    excess_electron_density = self.observables.excess_electron_density[
                        self.device.nd_result.orbital_inv
                    ]
                else:
                    excess_electron_density = self.observables.excess_electron_density
                np.save(
                    f"{output_dir}/excess_electron_density.npy",
                    (
                        xp.add.reduceat(
                            excess_electron_density,
                            offsets[:-1],
                        )
                        if self.config.qtbm.atom_resolved_outputs
                        else excess_electron_density
                    ),
                )
            if self.config.outputs.excess_hole_density:
                if self.config.electron.solver.order == "nested_dissection":
                    excess_hole_density = self.observables.excess_hole_density[
                        self.device.nd_result.orbital_inv
                    ]
                else:
                    excess_hole_density = self.observables.excess_hole_density
                np.save(
                    f"{output_dir}/excess_hole_density.npy",
                    (
                        xp.add.reduceat(
                            excess_hole_density,
                            offsets[:-1],
                        )
                        if self.config.qtbm.atom_resolved_outputs
                        else excess_hole_density
                    ),
                )

        comm.block.barrier()
        if self.config.outputs.bond_currents:
            if (
                comm.rank == 0
                and self.config.electron.solver.order == "nested_dissection"
            ):
                np.save(
                    f"{output_dir}/orbital_perm.npy",
                    self.device.nd_result.orbital_perm,
                )

            if comm.stack.rank == 0:
                data = get_host(self.observables.bond_currents)
                row_ind = get_host(self.bare_system_matrix.row_ind)
                col_ind = get_host(self.bare_system_matrix.col_ind)

                out = sps.csr_matrix(
                    (data, (row_ind, col_ind)),
                    shape=(
                        int(
                            self.device.row_offsets[comm.block.rank + 1]
                            - self.device.row_offsets[comm.block.rank]
                        ),
                        self.device.num_orbitals,
                    ),
                )

                sps.save_npz(
                    f"{output_dir}/orbital_current_matrix_{comm.block.rank}.npz",
                    out,
                )

    def _compute_excess_charge_densities(self):
        """Computes the charge density from the local density of states.

        Returns
        -------
        excess_electron_density : NDArray
            The excess electron density computed from the local density
            of states.
        excess_hole_density : NDArray
            The excess hole density computed from the local density of
            states.
        """

        if len(self.observables.electron_ldos) == 0:
            raise ValueError(
                "Electron local density of states has not been computed. "
                "Please run the QTBM calculation with electron LDOS output enabled."
            )

        # Compute the spectral electron and hole densities.
        electron_density = xp.zeros(
            (self.device.num_orbitals, self.electron_energies.size)
        )
        hole_density = xp.zeros((self.device.num_orbitals, self.electron_energies.size))
        for contact, ldos in self.observables.electron_ldos.items():
            mu = contact.fermi_level - contact.voltage
            occupancy = fermi_dirac(
                self.electron_energies - mu,
                contact.temperature,
            )

            electron_density += occupancy * ldos.mean(axis=0) * 2  # Spin
            hole_density += (1 - occupancy) * ldos.mean(axis=0) * 2  # Spin

        # Find the reference contact mid-gap energy to separate
        # electrons and holes.
        for contact in self.device.contacts:
            if contact.voltage == 0:
                mid_gap_energy = contact.mid_gap_energy
                break
        else:  # Did not break, no reference contact found
            raise ValueError(
                "No reference contact with zero voltage found to determine mid-gap energy."
            )

        mid_gap_energy = self.device.potential + mid_gap_energy

        mask = self.electron_energies > mid_gap_energy[:, None]
        electron_density[~mask] = 0
        hole_density[mask] = 0

        excess_electron_density = xp.trapezoid(
            electron_density, self.electron_energies, axis=1
        )
        excess_hole_density = xp.trapezoid(hole_density, self.electron_energies, axis=1)

        return (
            excess_electron_density,
            excess_hole_density,
        )

    def set_potential(self, potential: NDArray):
        """Sets the potential for the QTBM calculation.

        This method can be used to update the potential for
        self-consistent calculations.

        Parameters
        ----------
        potential : NDArray
            The new potential values to be set in the system matrix.

        """
        if potential.shape[0] == self.device.atom_coordinates.shape[0]:
            if self.config.electron.solver.order == "nested_dissection":
                potential = potential[self.device.nd_result.atom_perm]
            # Upscale the potential to the number of orbitals
            orbitals_per_atom = [
                self.config.device.num_orbitals_per_atom.get(species, 1)
                for species in self.device.atomic_species
            ]
            potential = xp.repeat(potential, orbitals_per_atom, axis=0)
        elif self.config.electron.solver.order == "nested_dissection":
            potential = potential[self.device.nd_result.orbital_perm]

        self.device.potential = potential

    def get_charge_density(self) -> NDArray:
        """Gets the charge density from the QTBM calculation.

        This method integrates the local density of states to obtain the
        charge density. This is typically used in self-consistent
        calculations where the charge density is needed to update the
        potential.

        Returns
        -------
        charge_density : NDArray
            The computed charge density for the device.

        """
        if len(self.observables.electron_ldos) == 0:
            raise ValueError(
                "Electron local density of states has not been computed. "
                "Please run the QTBM calculation with electron LDOS output enabled."
            )

        electron_density, hole_density = self._compute_excess_charge_densities()
        charge_density = electron_density - hole_density

        # From orbital to atom resolved charge density.
        charge_density = np.add.reduceat(
            charge_density, self.device.orbital_offsets[:-1]
        )

        if self.config.electron.solver.order == "nested_dissection":
            # Electrostatics expects the original atom ordering.
            charge_density = charge_density[np.argsort(self.device.nd_result.atom_perm)]

        return charge_density

    @profiler.profile(label="QTBM", level="default", comm=comm)
    def run(self) -> None:
        """Runs the complete QTBM transport calculation."""
        if comm.rank == 0:
            print("Entering QTBM calculation", flush=True)

        comm.barrier()

        for kpoint_ind, kpoint in enumerate(self.device.kpoints):
            if comm.rank == 0:
                print(
                    f"Processing k-point {kpoint_ind+1} of {self.device.num_kpoints}",
                    flush=True,
                )

            for batch_start in range(0, len(self.local_energies), self.max_batch_size):
                with profiler.profile_range(
                    label="QTBM: Process energy batch", level="default"
                ):
                    energy_batch = self.local_energies[
                        batch_start : batch_start + self.max_batch_size
                    ]

                    if comm.rank == 0:
                        print(
                            f"Processing energies {batch_start} to {batch_start + len(energy_batch) - 1}",
                            flush=True,
                        )

                    for energy_ind, energy in enumerate(energy_batch):

                        self.bare_system_matrix.allocate_data()
                        self._assemble_bare_system_matrix(kpoint, energy)

                        # Compute the boundary self-energy and injection vector.
                        obc_results = {}
                        free_mempool()

                        with profiler.profile_range(
                            label="QTBM: Boundary conditions",
                            level="default",
                            comm=comm.block,
                        ):
                            # NOTE: Currently, need the full system
                            # matrix to be able to compute the
                            # self-energy. This is due to when
                            # boundaries stretch across ranks.
                            with profiler.profile_range(
                                label="QTBM: Boundary conditions unsymmetrize",
                                level="debug",
                                comm=comm.block,
                            ):
                                bare_system_matrix = (
                                    self.bare_system_matrix.expand_symmetry()
                                )

                            for contact in self.device.contacts:
                                obc_result = contact.compute_boundary(
                                    bare_system_matrix,
                                    list(kpoint * 2 * np.pi),
                                    return_modes_only=self.low_rank_obc,
                                )
                                if obc_result is not None:
                                    obc_results[contact] = obc_result

                        rhs = self._assemble_rhs(obc_results, energy_ind)

                        if rhs.size == 0:
                            # No modes are injected at this energy, so we
                            # can skip the calculation.
                            # NOTE: We should not syncronize after this
                            # point through the stack comm as not all
                            # ranks continue here.
                            self.bare_system_matrix.free_data()
                            del bare_system_matrix
                            continue

                        if not self.low_rank_obc:
                            self.bare_system_matrix.free_data()

                            # Assemble the full system matrix with the
                            # self-energy contributions from the
                            # contacts.
                            self.system_matrix.allocate_data()
                            self.system_matrix.data = 0.0
                            cache_id = id(self.bare_system_matrix)
                            # bare_system_matrix was unsymmetrized at the OBC
                            self.system_matrix.add_(
                                bare_system_matrix, cache_id=cache_id
                            )

                            self._add_sigma_to_system_matrix(
                                obc_results=obc_results,
                                energy_ind=energy_ind,
                            )

                        if not self.low_rank_obc:
                            # Free unsymmetrized bare matrix before the linear
                            # solve to minimize peak memory usage.
                            del bare_system_matrix
                            system_matrix = self.system_matrix
                        elif "upper" in self._solver.valid_views():
                            # Free unsymmetrized bare matrix before the linear
                            # solve to minimize peak memory usage.
                            del bare_system_matrix
                            system_matrix = self.bare_system_matrix
                        else:
                            # with profiler.profile_range(
                            #     label="QTBM: unsymmetrize",
                            #     level="debug",
                            #     comm=comm.block,
                            # ):
                            #     system_matrix = (
                            #         self.bare_system_matrix.expand_symmetry()
                            #     )

                            system_matrix = bare_system_matrix

                        # Solve for the wavefunction
                        if QTX_PROFILE_LEVEL == "debug":
                            print_memory_usage(
                                f"Before solving the linear system {batch_start + energy_ind}",
                                only_zero_rank=False,
                            )

                        # tmp = system_matrix.tocsr().get()
                        # import matplotlib.pyplot as plt
                        # plt.spy(tmp, markersize=0.1)
                        # plt.savefig(f"system_matrix_{comm.rank}.png", dpi=300)
                        # del tmp

                        # comm.block.barrier()

                        # import cupy as cp
                        # cp.cuda.Device().synchronize()
                        # cp.get_default_memory_pool().free_all_blocks()
                        # cp.get_default_pinned_memory_pool().free_all_blocks()

                        # # TODO: debug test
                        # rhs = rhs[:,0:1]
                        # nnz = system_matrix.tocsr().nnz

                        # total_nnz = comm.block._mpi_comm.allreduce(nnz)

                        # print(comm.rank, " nnz, nnz/(2**31) ", nnz, nnz/(2**31), total_nnz, total_nnz/(2**31), flush=True)

                        phi = self._solver.solve(
                            system_matrix.tocsr(),
                            rhs,
                        )

                        if QTX_PROFILE_LEVEL == "debug":
                            phi_all = comm.block.all_gather_v(phi, axis=0)
                            _abs_res = xp.sum(
                                xp.abs(system_matrix @ phi_all - rhs) ** 2,
                                keepdims=True,
                            )
                            _rhs_norm = xp.sum(xp.abs(rhs) ** 2, keepdims=True)

                            abs_res = xp.empty_like(_abs_res)
                            rhs_norm = xp.empty_like(_rhs_norm)

                            # allreduce to get the global residual
                            comm.block.all_reduce(_abs_res, abs_res)
                            comm.block.all_reduce(_rhs_norm, rhs_norm)

                            abs_res = xp.sqrt(abs_res)
                            rhs_norm = xp.sqrt(rhs_norm)

                            if comm.block.rank == 0:
                                print(
                                    f"Absolute residual for energy index {batch_start + energy_ind}: {abs_res[0]}",
                                    flush=True,
                                )
                                print(
                                    f"Relative residual for energy index {batch_start + energy_ind}: {abs_res[0] / (rhs_norm[0] + 1e-20)}",
                                    flush=True,
                                )

                        if self.low_rank_obc:
                            phi = self._recover_full_rank_wavefunction(
                                phi, obc_results, energy_ind
                            )

                        if not self.low_rank_obc:
                            self.system_matrix.free_data()

                        if self.config.qtbm.check_spillover_error:
                            self._check_spillover_error(
                                phi=phi,
                                local_energy_ind=energy_ind,
                                obc_results=obc_results,
                                kpoint=kpoint,
                                kpoint_ind=kpoint_ind,
                                energy=energy,
                            )
                        elif self.low_rank_obc:
                            self.bare_system_matrix.free_data()

                        # Compute transport observables
                        self._compute_observables(
                            phi,
                            energy_ind,
                            batch_start + energy_ind,
                            obc_results,
                            kpoint,
                            kpoint_ind,
                        )

                        del phi
                        del rhs

                        # Keep an end-of-energy memory report for all methods.
                        print_memory_usage(f"End of energy iteration {energy_ind}")
                        free_mempool()

        # Gather the observables
        if self.config.outputs.transmission:
            for key, transmission in self.observables.transmissions.items():
                self.observables.transmissions[key] = comm.stack.all_gather_v(
                    transmission, axis=1
                )
        if self.config.outputs.qtbm_electron_ldos:
            for contact, ldos in self.observables.electron_ldos.items():
                self.observables.electron_ldos[contact] = comm.stack.all_gather_v(
                    ldos, axis=2
                )

        if self.config.outputs.contact_current:
            self.observables.contact_currents = self._compute_current()

        if (
            self.config.outputs.excess_electron_density
            and self.config.outputs.excess_hole_density
        ):
            (
                self.observables.excess_electron_density,
                self.observables.excess_hole_density,
            ) = self._compute_excess_charge_densities()
        if self.config.outputs.bond_currents:
            # Reduce the bond currents across all stack processes to get the total bond currents
            temp = xp.empty_like(self.observables.bond_currents)
            comm.stack.all_reduce(self.observables.bond_currents, temp)
            self.observables.bond_currents = temp

        comm.barrier()
        self._write_outputs()

        comm.barrier()

        if comm.rank == 0:
            print("QTBM calculation complete", flush=True)
