# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Includes the scattering self-energy from the electron-photon interaction."""

import numpy as np
from scipy.constants import angstrom, epsilon_0, speed_of_light

from qttools import NDArray, xp
from qttools.comm import comm
from qttools.datastructures import DSDBSparse
from qttools.datastructures.routines import bd_sandwich
from qttools.profiling import Profiler
from qttools.toeplitz.toeplitz import periodize_layer
from qttools.utils.mpi_utils import get_section_sizes
from quatrex.contact.scba import SCBAContact, get_inverse_order, order_block
from quatrex.core.config import QuatrexConfig
from quatrex.core.sse import ScatteringSelfEnergy
from quatrex.device import SCBADevice
from quatrex.device.inputs import _assemble_kpoint, load_matrices

profiler = Profiler()


class SigmaPhoton(ScatteringSelfEnergy):
    """Computes the electron-photon self-energy.

    Parameters
    ----------
    config : QuatrexConfig
        The configuration object.
    device : SCBADevice
        The device providing the Hamiltonian, the orbital coordinates,
        and the contacts.
    electron_energies : NDArray, optional
        The electron energies.

    """

    def __init__(
        self,
        config: QuatrexConfig,
        device: SCBADevice,
        electron_energies: NDArray | None = None,
    ) -> None:
        """Initializes the self-energy."""
        self.dsdbsparse_type = config.compute.dsdbsparse_type
        self.device = device
        self.model = config.photon.model
        if config.photon.model == "negf":
            raise NotImplementedError

        if config.photon.model == "pseudo-scattering":
            self.photon_energy = config.photon.photon_energy

            if electron_energies is None:
                raise ValueError(
                    "Electron energies must be provided for pseudo-scattering model."
                )

            self.upshift = int(
                self.photon_energy / (electron_energies[1] - electron_energies[0])
            )
            self.downshift = self.upshift

            polarization = xp.array(config.photon.polarization, dtype=float)
            polarization = polarization / xp.linalg.norm(polarization)
            self.interaction_matrix = self.compute_interaction_matrix(
                polarization,
                device.hamiltonians,
                device.orbital_coordinates,
            )
            self._add_periodic_image_shifts(config, polarization)
            self.prefactor = (
                config.photon.light_intensity
                * angstrom**2
                / (2 * epsilon_0 * speed_of_light * self.photon_energy**2)
            )

            return

        raise ValueError(f"Unknown photon model: {config.photon.model}")

    def compute_interaction_matrix(
        self,
        polarization: NDArray,
        hamiltonian: DSDBSparse,
        orbital_positions: NDArray,
    ) -> DSDBSparse:
        """Computes the electron-photon interaction matrix.

        This is the commutator i * [r, H] along the polarization, in
        eV * Angstrom. It does not contain the light intensity.

        Note
        ----
        The photon carries no momentum, so the interaction matrix is
        diagonal in k. The distances here are those between orbitals in
        the same transverse cell. The lattice vectors to the periodic
        images are added in `_add_periodic_image_shifts`.

        Parameters
        ----------
        polarization : NDArray
            The normalized polarization vector of the light.
        hamiltonian : DSDBSparse
            The device Hamiltonian.
        orbital_positions : NDArray
            The orbital coordinates in Angstrom.

        Returns
        -------
        DSDBSparse
            The interaction matrix. It has the same sparsity pattern as
            the Hamiltonian.

        """
        interaction_matrix = self.dsdbsparse_type.empty_like(hamiltonian)
        if hamiltonian.symmetry is not None:
            interaction_matrix.symmetry = "hermitian"
        interaction_matrix.allocate_data()

        rows, cols = hamiltonian.spy()
        distances = (orbital_positions[rows] - orbital_positions[cols]) @ polarization
        interaction_matrix.data = 1j * distances * hamiltonian.data
        return interaction_matrix

    def _add_periodic_image_shifts(
        self, config: QuatrexConfig, polarization: NDArray
    ) -> None:
        """Adds the distances to the transverse periodic images.

        The Hamiltonian at a k-point is the sum of exp(i k R) H(R) over
        the transverse lattice vectors R, and the distance of the
        hopping H_ij(R) is r_i - r_j - R. This adds the part from R, i.e.
        the sum of -i * R * exp(i k R) H(R) along the polarization. It
        vanishes if the polarization is perpendicular to all R.

        Parameters
        ----------
        config : QuatrexConfig
            The configuration object.
        polarization : NDArray
            The normalized polarization vector of the light.

        """
        shifts = xp.asarray(self.device.lattice_vectors) @ polarization
        shifts["abc".index(config.device.transport_direction)] = 0.0
        if not xp.any(shifts):
            return

        matrix_dict = {
            cell: -1j * float(xp.asarray(cell) @ shifts) * matrix
            for cell, matrix in load_matrices(config, "hamiltonian").items()
            if any(cell)
        }
        if not matrix_dict:
            return

        _assemble_kpoint(
            out_matrix=self.interaction_matrix,
            matrix_dict=matrix_dict,
            kpoint_grid=np.array(config.device.kpoint_grid),
            kpoint_shift=np.array(config.device.kpoint_shift),
            kshift=0,
        )

    def _contact_spillover_sandwich(
        self, g_: DSDBSparse, sigma_: DSDBSparse, contact: SCBAContact
    ) -> None:
        """Adds the lead contribution to M @ G @ M at a contact.

        Parameters
        ----------
        g_ : DSDBSparse
            The lesser or greater Green's function.
        sigma_ : DSDBSparse
            The sandwich product to which the correction is added.
        contact : SCBAContact
            The contact for which to apply the spillover correction.

        """
        order = contact.order
        inverse_order = get_inverse_order(order)
        diagonal_inds = contact.diagonal_inds
        upper_inds = contact.upper_inds
        lower_inds = upper_inds[::-1]

        (m_10, m_00, m_01), (g_10, g_00, g_01) = (
            periodize_layer(
                tuple(
                    order_block(matrix.blocks[*inds], order)
                    for inds in (lower_inds, diagonal_inds, upper_inds)
                ),
                block_sections=contact.transport_repetitions,
            )
            for matrix in (self.interaction_matrix, g_)
        )

        sigma_.blocks[*diagonal_inds] += order_block(
            m_10 @ g_01 @ m_00 + m_00 @ g_10 @ m_01 + m_10 @ g_00 @ m_01, inverse_order
        )
        sigma_.blocks[*upper_inds] += order_block(m_10 @ g_01 @ m_01, inverse_order)
        if sigma_.symmetry is None:
            sigma_.blocks[*lower_inds] += order_block(m_10 @ g_10 @ m_01, inverse_order)

    def _apply_spillover_sandwich(self, g_: DSDBSparse, sigma_: DSDBSparse) -> None:
        """Adds the lead contributions to M @ G @ M at all contacts.

        Parameters
        ----------
        g_ : DSDBSparse
            The lesser or greater Green's function.
        sigma_ : DSDBSparse
            The sandwich product to which the correction is added.

        """
        for contact in self.device.contacts:
            if comm.block.rank == contact.owning_rank:
                self._contact_spillover_sandwich(g_, sigma_, contact)

    @profiler.profile(label="SigmaPhoton", level="default", comm=comm)
    def compute(
        self,
        g_lesser: DSDBSparse,
        g_greater: DSDBSparse,
        out: tuple[DSDBSparse, ...],
        d_lesser: NDArray | DSDBSparse | None = None,
        d_greater: NDArray | DSDBSparse | None = None,
    ):
        """Computes the electron-photon self-energy.

        Parameters
        ----------
        g_lesser : DSDBSparse
            The lesser Green's function.
        g_greater : DSDBSparse
            The greater Green's function.
        out : tuple[DSDBSparse, ...]
            The output matrices for the self-energy. The order is
            sigma_lesser, sigma_greater, sigma_retarded_hermitian.

        """
        if self.model == "pseudo-scattering":

            return self._compute_pseudo_scattering(g_lesser, g_greater, out)

    def _compute_pseudo_scattering(
        self,
        g_lesser: DSDBSparse,
        g_greater: DSDBSparse,
        out: tuple[DSDBSparse, ...],
    ) -> None:
        """Computes the photon self-energy of a coherent and monochromatic light beam.

        Parameters
        ----------
        g_lesser : DSDBSparse
            The lesser Green's function.
        g_greater : DSDBSparse
            The greater Green's function.
        out : tuple[DSDBSparse, ...]
            The output matrices for the self-energy. The order is
            sigma_lesser, sigma_greater, sigma_retarded_hermitian. The
            Hermitian part of the retarded self-energy is neglected.

        """
        sigma_lesser, sigma_greater, __ = out
        # The matrix products need the stack distribution.
        for m in (g_lesser, g_greater):
            m.dtranspose() if m.distribution_state != "stack" else None

        local_blocks, _ = get_section_sizes(
            len(self.interaction_matrix.block_sizes), comm.block.size
        )
        start_block = sum(local_blocks[: comm.block.rank])
        end_block = start_block + local_blocks[comm.block.rank]

        lesser = self.dsdbsparse_type.empty_like(sigma_lesser)
        greater = self.dsdbsparse_type.empty_like(sigma_greater)
        for m in (lesser, greater):
            m.allocate_data()
            m.data = 0.0

        # Enforce that the block sizes are the same. NOTE: This triggers
        # a block-reordering in the DSDBSparse object.
        self.interaction_matrix.block_sizes = g_lesser.block_sizes

        # locally compute sigma^<> = prefactor * M G^<> M for local energies

        bd_sandwich(
            self.interaction_matrix,
            g_lesser,
            out=lesser,
            start_block=start_block,
            end_block=end_block,
        )
        self._apply_spillover_sandwich(g_lesser, lesser)
        lesser.data *= self.prefactor
        # prefactor * M@G^<@M

        bd_sandwich(
            self.interaction_matrix,
            g_greater,
            out=greater,
            start_block=start_block,
            end_block=end_block,
        )
        self._apply_spillover_sandwich(g_greater, greater)
        greater.data *= self.prefactor
        # prefactor * M@G^>@M

        # The energy shifts need the nnz distribution. The Green's functions
        # are transposed back, as other interactions expect them in nnz
        # distribution.
        for m in (g_lesser, g_greater, sigma_lesser, sigma_greater, lesser, greater):
            m.dtranspose() if m.distribution_state != "nnz" else None

        num_energies = sigma_greater.data.shape[0]

        if self.upshift > num_energies or self.downshift > num_energies:
            raise RuntimeError

        sigma_greater.data[self.upshift :, ...] += greater.data[: -self.upshift, ...]
        sigma_greater.data[: -self.downshift, ...] += greater.data[
            self.downshift :, ...
        ]

        sigma_lesser.data[self.upshift :, ...] += lesser.data[: -self.upshift, ...]
        sigma_lesser.data[: -self.downshift, ...] += lesser.data[self.downshift :, ...]

        # NOTE: The skew-Hermitian part of the retarded self-energy is
        # assembled from the lesser and greater parts in the solver.
