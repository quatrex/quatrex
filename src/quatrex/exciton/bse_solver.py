# Copyright (c) 2024 ETH Zurich and the authors of the quatrex package.

import time

import numpy as np
import scipy.sparse as sps

from qttools import NDArray, sparse, xp
from qttools.comm import comm
from qttools.datastructures import DSDBSparse
from qttools.datastructures.dsdbsparse import symmetry_ops
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import get_host
from qttools.utils.mpi_utils import get_local_slice, get_section_sizes
from quatrex.core.config import QuatrexConfig
from quatrex.core.subsystem import SubsystemSolver
from quatrex.device import SCBADevice
from quatrex.exciton.pair_interactions import (
    lookup_positions,
    onebody_lookup,
    pair_basis_sparsity,
    pair_basis_to_onebody_basis,
    row_extents,
    smallest_block_size,
)

profiler = Profiler()


def _full_elements(matrix: DSDBSparse) -> tuple[np.ndarray, np.ndarray]:
    """Returns the indices of all the non-zero elements of a matrix.

    The elements are in the ordering of the data of the matrix. With
    symmetric storage, only the upper triangle is stored. The mirrored
    off-diagonal elements are then appended after the stored ones, in
    the ordering of their stored partners.

    Parameters
    ----------
    matrix : DSDBSparse
        The matrix.

    Returns
    -------
    rows : np.ndarray
        The row indices of all the non-zero elements.
    cols : np.ndarray
        The column indices of all the non-zero elements.

    """
    rows = np.asarray(get_host(matrix.rows))
    cols = np.asarray(get_host(matrix.cols))
    if matrix.symmetry is None:
        return rows, cols
    mirrored = rows != cols
    return (
        np.concatenate((rows, cols[mirrored])),
        np.concatenate((cols, rows[mirrored])),
    )


def _full_data(matrix: DSDBSparse) -> NDArray:
    """Returns the data of all the non-zero elements of a matrix.

    This matches the ordering of `_full_elements`. With symmetric
    storage, the data of the mirrored elements is reconstructed from
    the symmetry of the matrix, otherwise the data is returned as is.

    Parameters
    ----------
    matrix : DSDBSparse
        The matrix.

    Returns
    -------
    NDArray
        The data of all the non-zero elements along the last axis.

    """
    if matrix.symmetry is None:
        return matrix.data
    mirrored = xp.asarray(matrix.rows != matrix.cols)
    return xp.concatenate(
        (matrix.data, symmetry_ops[matrix.symmetry](matrix.data[..., mirrored])),
        axis=-1,
    )


def _skew_hermitian_part(a: NDArray) -> NDArray:
    """Returns the skew-hermitian part of a matrix.

    The lesser and greater screened interactions are skew-hermitian.
    This symmetry is assumed downstream, with symmetric storage only
    the upper triangle is kept.

    Parameters
    ----------
    a : NDArray
        The matrix.

    Returns
    -------
    NDArray
        The skew-hermitian part $(A - A^\\dagger) / 2$.

    """
    return (a - a.conj().T) / 2


class ExcitonSolver(SubsystemSolver):
    """Solves the exciton dynamics.

    Parameters
    ----------
    config : QuatrexConfig
        The quatrex simulation configuration.
    device : SCBADevice
        The device for which to solve the subsystem.
    energies : NDArray
        The exciton energies at which to solve.
    electron_energies : NDArray
        The electron energies of the single-particle Green's functions.

    """

    system = "exciton"

    def __init__(
        self,
        config: QuatrexConfig,
        device: SCBADevice,
        energies: NDArray,
        electron_energies: NDArray,
        dtype=xp.complex128,
    ) -> None:
        super().__init__(config, device, energies)

        sparsity_pattern = device.sparsity_pattern

        self.local_energies = get_local_slice(energies, comm.stack)
        self.dtype = dtype

        if comm.rank == 0:
            print(
                "=========================================================", flush=True
            )
            print(" Initializing BSE solver...", flush=True)
            print(" System info ", flush=True)
        self.electron_energies = electron_energies
        self.exciton_energies = energies
        # The sparsity pattern of the single-particle GF.
        num_sites = sparsity_pattern.shape[0]
        self.num_sites = num_sites
        self.sparsity = sparsity_pattern.tocoo()
        if comm.rank == 0:
            print(f"  1-particle matrix NNZ ={self.sparsity.nnz}", flush=True)
        self._load_coulomb_matrix()

    def _calc_pair_basis(self, rows: NDArray, cols: NDArray):
        """Computes the pair basis, its sparsity pattern and block sizes.

        The pair basis is the set of non-zero elements of the
        single-particle matrices. It is put in an arrowhead ordering:
        the diagonal pairs (i, i) come first and make up the tip,
        followed by the off-diagonal pairs ordered by their first site.
        In this ordering, the pair matrix is block-tridiagonal with an
        arrowhead (BTA).

        Everything is computed from the non-zero elements only, so the
        cost scales with the number of non-zero elements of the pair
        matrix.

        Parameters
        ----------
        rows : NDArray
            The row indices of the non-zero elements of the
            single-particle matrices, in the ordering of their data.
        cols : NDArray
            The column indices of the non-zero elements of the
            single-particle matrices, in the ordering of their data.

        """
        if comm.rank == 0:
            print("  1-particle DoF (N) =", self.num_sites, flush=True)
            print("  2-particle DoF (N^2) =", self.num_sites**2, flush=True)
            print(
                " Computing 2-particle matrix sparsity pattern...",
                flush=True,
            )

        # NOTE: The data of a DSDBSparse matrix is not stored in the
        # row-major ordering of a COO matrix, but sorted by blocks. The
        # ordering of the single-particle data therefore has to come
        # from the matrices themselves.
        row = np.asarray(get_host(rows))
        col = np.asarray(get_host(cols))
        num_pairs = row.size
        self._onebody_rows = row
        self._onebody_cols = col

        # Permute the single-particle elements into the arrowhead
        # ordering of the pair basis: diagonal pairs first, then the
        # off-diagonal pairs by row and column. This does not depend on
        # the ordering of the single-particle data.
        perm = np.lexsort((col, row, row != col))
        perm_row = row[perm]
        perm_col = col[perm]
        self.permutation = perm
        self.permuted_sparsity = sparse.coo_matrix(
            sps.coo_matrix(
                (np.ones(num_pairs, dtype=np.bool_), (perm_row, perm_col)),
                shape=(self.num_sites, self.num_sites),
            )
        )

        # Lookup from matrix indices (i, j) to the position of the
        # element in the single-particle data, and to the position of
        # the pair in the pair basis.
        indptr, indices, data_positions = onebody_lookup(row, col, self.num_sites)
        inverse_permutation = np.empty(num_pairs, dtype=np.int64)
        inverse_permutation[perm] = np.arange(num_pairs)
        self._lookup = (indptr, indices, inverse_permutation[data_positions])

        pair_row, pair_col = pair_basis_sparsity(perm_row, perm_col, *self._lookup)
        self.pair_sparsity_bta = sparse.coo_matrix(
            sps.coo_matrix(
                (np.ones(pair_row.size, dtype=np.bool_), (pair_row, pair_col)),
                shape=(num_pairs, num_pairs),
            )
        )

        self.nnz = pair_row.size
        self.size = num_pairs  # size of the pair-interaction matrix
        self.tipsize = self.num_sites

        if comm.rank == 0:
            print(" Determine BTA block sizes...", flush=True)
        first, last = row_extents(
            pair_row, pair_col, num_pairs - self.tipsize, self.tipsize
        )
        self.arrow_blocksize = int(smallest_block_size(first, last))
        self.arrow_num_blocks = int(
            np.ceil((self.size - self.tipsize) / self.arrow_blocksize)
        )
        self.arrowsize = int(self.arrow_blocksize) * int(self.arrow_num_blocks)
        self.bta_totalsize = self.arrowsize + self.tipsize

        # Template of the pair matrices L0 in the BTA layout.
        self.num_E = self.exciton_energies.shape[0]
        coo = sparse.coo_matrix(
            (
                xp.zeros(self.nnz, dtype=self.dtype),
                (self.pair_sparsity_bta.row, self.pair_sparsity_bta.col),
            ),
            shape=(self.bta_totalsize, self.bta_totalsize),
        )
        block_sizes = np.array(
            [int(self.tipsize)]
            + [int(self.arrow_blocksize)] * int(self.arrow_num_blocks)
        )
        self._L0_template = self.config.compute.dsdbsparse_type.from_sparray(
            coo, block_sizes, (self.num_E,), allocate=False
        )

        if comm.rank == 0:
            print(" Computing cross product indices BTA...", flush=True)
        # NOTE: Both index arrays follow the ordering of the data of the
        # pair matrices, which is sorted by blocks and not the ordering
        # of the pair sparsity pattern. The factors are read from the
        # single-particle data in its own ordering.
        self.ik_bta, self.Lj_bta = pair_basis_to_onebody_basis(
            get_host(self._L0_template.rows),
            get_host(self._L0_template.cols),
            perm_row,
            perm_col,
            indptr,
            indices,
            data_positions,
        )

        if comm.rank == 0:
            print("  +--------------- BTA ordering ------------------+ ")
            print(
                "  + compressed 2-particle matrix size =",
                self.bta_totalsize,
                flush=True,
            )
            print("  + arrow size=", self.arrowsize, flush=True)
            print("  + arrow block size=", self.arrow_blocksize, flush=True)
            print("  + arrow number of blocks=", self.arrow_num_blocks, flush=True)
            print("  + tip size=", self.tipsize, flush=True)
            print("  + nonzero elements=", self.nnz / 1e6, " Million", flush=True)
            print(
                "  + nonzero ratio = ",
                self.nnz / (self.bta_totalsize) ** 2 * 100,
                " %",
                flush=True,
            )
            print(
                "=========================================================",
                flush=True,
            )

    def _pair_index(self, rows: NDArray, cols: NDArray) -> np.ndarray:
        """Returns the position of the pairs (rows, cols) in the pair basis.

        Parameters
        ----------
        rows : NDArray
            The first site of each pair.
        cols : NDArray
            The second site of each pair.

        Returns
        -------
        np.ndarray
            The position of each pair in the arrowhead-ordered pair
            basis.

        """
        inds = lookup_positions(
            *self._lookup, np.asarray(get_host(rows)), np.asarray(get_host(cols))
        )
        if inds.size and inds.min() < 0:
            raise ValueError("A requested pair is not in the pair basis.")
        return inds

    def _load_coulomb_matrix(self):
        """Takes the bare Coulomb matrix from the device."""
        self.coulomb_matrix = self.device.coulomb_matrix

    def _compute_obc(self) -> None:
        """Computes open boundary conditions."""
        pass

    @profiler.profile(label="ExcitonSolver", level="default", comm=comm)
    def solve(
        self,
        g_greater: DSDBSparse,
        g_lesser: DSDBSparse,
        screened_coulomb: DSDBSparse,
        out: tuple[DSDBSparse, ...],
    ):
        """Solves for the 2-particle Green's function.

        Parameters
        ----------
        g_lesser : DSDBSparse
            The 1-particle lesser Green's function.
        g_greater : DSDBSparse
            The 1-particle greater Green's function.
        out : tuple[DSDBSparse, ...]
            The output matrices. The order is (lesser, greater,
            retarded).
        """
        # NOTE: The pair basis is made of all the non-zero elements of
        # the single-particle matrices, also the ones that are not
        # stored because of symmetric storage.
        rows, cols = _full_elements(g_greater)
        if not hasattr(self, "pair_sparsity_bta"):
            self._calc_pair_basis(rows, cols)
        for matrix in (g_greater, g_lesser):
            other_rows, other_cols = _full_elements(matrix)
            if not (
                np.array_equal(other_rows, self._onebody_rows)
                and np.array_equal(other_cols, self._onebody_cols)
            ):
                raise ValueError(
                    "The Green's functions do not have the elements "
                    "that the pair basis was computed for."
                )

        self._alloc_L0_bta()

        self._calc_kernel_bta(screened_coulomb)

        self._calc_L0_less_fft_bta(g_greater, g_lesser, self.electron_energies)

        P2, P2_lesser, P2_greater = self._solve_L_interacting_BTA()

        if out is not None:
            kernel_tip = self.kernel_bta[: self.tipsize, : self.tipsize]
            reorder = self.permuted_sparsity.row[: self.tipsize]
            k = kernel_tip[reorder[:, None], reorder]

            w_lesser, w_greater = out

            # NOTE: Only the exciton energies are filled in below. The
            # data of the output matrices is not initialized when it is
            # allocated, so the other energies have to be zeroed here.
            w_lesser.data[:] = 0.0
            w_greater.data[:] = 0.0

            if comm.rank == 0:
                print(" Computing W...", flush=True)

            for ie in range(self.exciton_energies.shape[0]):

                tmp = _skew_hermitian_part((k @ P2_lesser[:, :, ie]).imag * 1j)
                w_lesser.data[ie, :] = tmp[w_lesser.rows, w_lesser.cols]

                tmp = _skew_hermitian_part((k @ P2_greater[:, :, ie]).imag * 1j)
                w_greater.data[ie, :] = tmp[w_greater.rows, w_greater.cols]

        # if comm.rank == 0:
        #     print("Writing output of BSE for debug...", flush=True)
        # if not os.path.exists(self.config.output_dir):
        #     os.mkdir(self.config.output_dir)
        # filename = "BSE_P2R"
        # xp.save(self.config.output_dir / filename, P2)

        # filename = "BSE_P2L"
        # xp.save(self.config.output_dir / filename, P2_lesser)

        # filename = "BSE_P2G"
        # xp.save(self.config.output_dir / filename, P2_greater)

        self._free_L0_bta()

        return

    def compute_static_screening(
        self, w_lesser: DSDBSparse, w_greater: DSDBSparse, energies: NDArray
    ) -> DSDBSparse:
        """Computes the statically screened interaction of the kernel.

        The retarded screened interaction at zero energy follows from
        the lesser and greater ones through the Kramers-Kronig relation

        $$
        W^R(0) = V - \\frac{i}{2 \\pi} \\, \\mathcal{P} \\int d\\omega \\,
            \\frac{W^>(\\omega) - W^<(\\omega)}{\\omega}.
        $$

        Only the positive energies are stored. The negative ones follow
        from the bosonic symmetry $W^<_{ij}(-\\omega) = W^>_{ji}(\\omega)$,
        so that with $D = W^> - W^<$

        $$
        W^R_{ij}(0) = V_{ij} - \\frac{i}{2 \\pi} \\int_0^\\infty d\\omega \\,
            \\frac{D_{ij}(\\omega) + D_{ji}(\\omega)}{\\omega}.
        $$

        Parameters
        ----------
        w_lesser : DSDBSparse
            The lesser screened interaction, without the bare part.
        w_greater : DSDBSparse
            The greater screened interaction, without the bare part.
        energies : NDArray
            The equally spaced, non-negative energies of the screened
            interaction. The first one is the zero energy and is left
            out of the integral.

        Returns
        -------
        DSDBSparse
            The statically screened interaction, with the sparsity of
            the bare interaction.

        """
        # TODO: This sums over the local energies only, as the rest of
        # the exciton solver it does not work on several ranks yet.
        energies = get_host(energies)
        weights = np.zeros(energies.size)
        weights[1:] = (energies[1] - energies[0]) / energies[1:]
        weights = xp.asarray(weights)

        difference = _full_data(w_greater) - _full_data(w_lesser)
        integral = xp.tensordot(weights, difference, axes=(0, 0))
        del difference

        # The transposed elements.
        rows, cols = _full_elements(w_lesser)
        lookup = onebody_lookup(rows, cols, self.num_sites)
        transposed = lookup_positions(*lookup, cols, rows)
        if transposed.size and transposed.min() < 0:
            raise ValueError("The screened interaction is not structurally symmetric.")
        correction = -1j / (2 * np.pi) * (integral + integral[..., transposed])

        V = self.coulomb_matrix
        inds = lookup_positions(
            *lookup, np.asarray(get_host(V.rows)), np.asarray(get_host(V.cols))
        )
        if inds.size and inds.min() < 0:
            raise ValueError(
                "The bare interaction has elements outside of the "
                "sparsity pattern of the screened interaction."
            )
        static = self.config.compute.dsdbsparse_type.empty_like(V)
        static.allocate_data()
        static.data[:] = V.data
        static.data[:] += correction[..., inds]

        return static

    def _alloc_L0_bta(self):
        """Allocates the non-interacting two-particle Green's function L0 in BTA ordering."""
        if comm.rank == 0:
            print("  Allocating L0 in BTA ordering...", flush=True)

        dsdbsparse_type = self.config.compute.dsdbsparse_type
        self.L0_lesser_bta = dsdbsparse_type.empty_like(self._L0_template)
        self.L0_greater_bta = dsdbsparse_type.empty_like(self._L0_template)
        self.L0_r_bta = dsdbsparse_type.empty_like(self._L0_template)
        for matrix in (self.L0_lesser_bta, self.L0_greater_bta, self.L0_r_bta):
            matrix.allocate_data()
            matrix.data[:] = 0.0

    def _calc_kernel_bta(self, screened_coulomb_matrix):
        if comm.rank == 0:
            print(" Calculating BSE kernel in BTA ordering...", flush=True)

        V = self.coulomb_matrix
        W = screened_coulomb_matrix

        self.kernel_bta = sps.lil_array(
            (self.size, self.size),
            dtype=self.dtype,
        )
        V_rows, V_cols = _full_elements(V)
        rows = self._pair_index(V_rows, V_rows)
        cols = self._pair_index(V_cols, V_cols)
        self.kernel_bta[rows, cols] = -get_host(_full_data(V))

        rows = self._pair_index(*_full_elements(W))
        cols = rows
        self.kernel_bta[rows, cols] += get_host(_full_data(W)).reshape(-1, rows.size)[0]

        self.kernel_bta *= 1j
        self.kernel_bta = sparse.csr_matrix(self.kernel_bta)

    def _free_L0_bta(self):
        del self.L0_greater_bta
        del self.L0_lesser_bta
        del self.L0_r_bta
        return

    def _calc_L0_less_fft_bta(
        self,
        GG: DSDBSparse,
        GL: DSDBSparse,
        G_energies: NDArray,
        step_E: int = 1,
        batch_size: int = 10000,
    ):
        if self.L0_lesser_bta.distribution_state == "stack":
            self.L0_lesser_bta.dtranspose()
            self.L0_greater_bta.dtranspose()
            self.L0_r_bta.dtranspose()

        if GG.distribution_state == "stack":
            GG.dtranspose()

        if GL.distribution_state == "stack":
            GL.dtranspose()

        if comm.rank == 0:
            print("  Calculating L0 BTA...", flush=True)
        start_time = time.time()

        G_nen = GG.shape[0]
        prefactor = (
            -1j / np.pi * (G_energies[1] - G_energies[0])
        )  # only works for equispaced energies

        n = GG.shape[0] + GL.shape[0] - 1

        GG_fft = xp.fft.fftn(_full_data(GG), (n,), axes=(0,))
        GL_fft = xp.fft.fftn(_full_data(GL)[::-1], (n,), axes=(0,))

        batch_counts, _ = get_section_sizes(
            self.nnz,
            int(np.ceil(self.nnz / batch_size)),
        )

        batch_displacements = np.cumsum(np.concatenate(([0], np.array(batch_counts))))

        for start, end in zip(batch_displacements, batch_displacements[1:]):
            batch = slice(start, end)

            L_t = xp.multiply(
                GG_fft[:, self.ik_bta[batch]], GL_fft[:, self.Lj_bta[batch]]
            )

            LG = prefactor * xp.fft.ifftn(L_t, axes=(0,))
            self.L0_greater_bta.data[..., batch] = LG[
                G_nen - 1 : G_nen - 1 + self.num_E * step_E : step_E
            ]

            self.L0_lesser_bta.data[..., batch] = -LG[
                -G_nen : -G_nen - self.num_E * step_E : -step_E
            ].conj()

        self.L0_r_bta.data = (
            1j * xp.imag(self.L0_greater_bta.data - self.L0_lesser_bta.data) / 2
        )

        finish_time = time.time()

        print(
            " rank ", comm.rank, "compute time=", finish_time - start_time, flush=True
        )

        # transpose to stack distribution
        self.L0_lesser_bta.dtranspose()
        self.L0_greater_bta.dtranspose()
        self.L0_r_bta.dtranspose()

        return

    def _solve_L_interacting_BTA(
        self,
        return_P3: bool = False,
        return_L: bool = False,
    ):
        if comm.rank == 0:
            print(" Solve BSE ...", flush=True)

        if self.L0_r_bta.distribution_state != "stack":
            self.L0_r_bta.dtranspose()

        # NOTE: serinv is only needed for the BSE solve and is not a
        # dependency of the package, so it is imported lazily.
        try:
            from serinv.algs import ddbtasinv
        except ImportError as e:
            raise ImportError(
                "The exciton solver requires the `serinv` package."
            ) from e

        start_time = time.time()

        kernel_tip = self.kernel_bta[: self.tipsize, : self.tipsize]
        kernel_diag = xp.zeros(int(self.bta_totalsize - self.tipsize), dtype=self.dtype)
        kernel_diag[: int(self.size - self.tipsize)] = self.kernel_bta[
            self.tipsize :, self.tipsize :
        ].diagonal()

        A_arrow_right_blocks = xp.zeros(
            (int(self.arrow_num_blocks), int(self.arrow_blocksize), int(self.tipsize)),
            dtype=self.L0_r_bta.dtype,
        )
        A_arrow_bottom_blocks = xp.zeros(
            (int(self.arrow_num_blocks), int(self.tipsize), int(self.arrow_blocksize)),
            dtype=self.L0_r_bta.dtype,
        )
        A_diagonal_blocks = xp.zeros(
            (
                int(self.arrow_num_blocks),
                int(self.arrow_blocksize),
                int(self.arrow_blocksize),
            ),
            dtype=self.L0_r_bta.dtype,
        )
        A_upper_diagonal_blocks = xp.zeros(
            (
                int(self.arrow_num_blocks - 1),
                int(self.arrow_blocksize),
                int(self.arrow_blocksize),
            ),
            dtype=self.L0_r_bta.dtype,
        )
        A_lower_diagonal_blocks = xp.zeros(
            (
                int(self.arrow_num_blocks - 1),
                int(self.arrow_blocksize),
                int(self.arrow_blocksize),
            ),
            dtype=self.L0_r_bta.dtype,
        )

        local_nen = self.L0_r_bta.local_stack_shape[0]
        P2 = xp.zeros(
            (self.tipsize, self.tipsize, local_nen), dtype=self.L0_r_bta.dtype
        )
        P2_lesser = xp.zeros(
            (self.tipsize, self.tipsize, local_nen), dtype=self.L0_lesser_bta.dtype
        )
        P2_greater = xp.zeros(
            (self.tipsize, self.tipsize, local_nen), dtype=self.L0_greater_bta.dtype
        )

        # P3 = xp.zeros(
        #     (self.tipsize, self.blocksize * self.arrow_num_blocks, local_nen),
        #     dtype=self.L0_r_bta.dtype,
        # )

        for ie in range(local_nen):

            print(" rank=", comm.rank, "ie=", ie + 1, "/", local_nen, flush=True)

            # build system matrix: A = I - L0 @ K
            # Note: SerinV takes BTA pointing down, so the block ordering should be reversed and
            #       each block matrix should be transposed and flipped.

            A_arrow_tip_block = xp.transpose(
                xp.flip(
                    -self.L0_r_bta.stack[ie].blocks[0, 0] @ kernel_tip
                    + xp.eye(self.tipsize)
                )
            )

            for k in range(self.arrow_num_blocks):
                A_diagonal_blocks[-k - 1, :, :] = xp.transpose(
                    xp.flip(
                        -self.L0_r_bta.stack[ie].blocks[k + 1, k + 1]
                        @ xp.diag(
                            kernel_diag[
                                self.arrow_blocksize
                                * k : self.arrow_blocksize
                                * (k + 1)
                            ]
                        )
                    )
                    + xp.eye(int(self.arrow_blocksize))
                )

            for k in range(self.arrow_num_blocks - 1):
                A_upper_diagonal_blocks[-k - 1, :, :] = xp.transpose(
                    xp.flip(
                        -self.L0_r_bta.stack[ie].blocks[k + 1, k + 2]
                        @ xp.diag(
                            kernel_diag[
                                self.arrow_blocksize
                                * (k + 1) : self.arrow_blocksize
                                * (k + 2)
                            ]
                        )
                    )
                )
                A_lower_diagonal_blocks[-k - 1, :, :] = xp.transpose(
                    xp.flip(
                        -self.L0_r_bta.stack[ie].blocks[k + 2, k + 1]
                        @ xp.diag(
                            kernel_diag[
                                self.arrow_blocksize
                                * (k) : self.arrow_blocksize
                                * (k + 1)
                            ]
                        )
                    )
                )

            for k in range(self.arrow_num_blocks):
                A_arrow_bottom_blocks[-k - 1, :, :] = xp.transpose(
                    xp.flip(-self.L0_r_bta.stack[ie].blocks[k + 1, 0] @ kernel_tip)
                )
                A_arrow_right_blocks[-k - 1, :, :] = xp.transpose(
                    xp.flip(
                        -self.L0_r_bta.stack[ie].blocks[0, k + 1]
                        @ xp.diag(
                            kernel_diag[
                                self.arrow_blocksize
                                * k : self.arrow_blocksize
                                * (k + 1)
                            ]
                        )
                    )
                )

            # solve system matrix

            (
                X_diagonal_blocks_serinv,
                X_lower_diagonal_blocks_serinv,
                X_upper_diagonal_blocks_serinv,
                X_arrow_bottom_blocks_serinv,
                X_arrow_right_blocks_serinv,
                X_arrow_tip_block_serinv,
            ) = ddbtasinv(
                A_diagonal_blocks,
                A_lower_diagonal_blocks,
                A_upper_diagonal_blocks,
                A_arrow_bottom_blocks,
                A_arrow_right_blocks,
                A_arrow_tip_block,
            )

            # first, we need to transpose and flip back the BTA matrix output from SerinV
            # extract P2 from the tip of BTA matrix L =  A^{-1} @ L0, and P2 := -i L_tip

            tmp = (
                -1j
                * xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                @ self.L0_r_bta.stack[ie].blocks[0, 0]
            )
            for k in range(self.arrow_num_blocks):
                tmp += (
                    -1j
                    * xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_r_bta.stack[ie].blocks[k + 1, 0]
                )

            reorder = self.permuted_sparsity.row[: self.tipsize]
            P2[reorder[:, None], reorder, ie] = tmp[:, :]

            # P2 lesser

            tmp = (
                -1j
                * xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                @ self.L0_lesser_bta.stack[ie].blocks[0, 0]
                @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
            )
            for k in range(self.arrow_num_blocks):
                tmp += (
                    -1j
                    * xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_lesser_bta.stack[ie].blocks[k + 1, 0]
                    @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
                )
                tmp += (
                    -1j
                    * xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                    @ self.L0_lesser_bta.stack[ie].blocks[0, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )

                tmp += (
                    -1j
                    * xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_lesser_bta.stack[ie].blocks[k + 1, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )
                if k < self.arrow_num_blocks - 1:
                    tmp += (
                        -1j
                        * xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :])
                        )
                        @ self.L0_lesser_bta.stack[ie].blocks[k + 1, k + 2]
                        @ xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :].T.conj())
                        )
                    )
                    tmp += (
                        -1j
                        * xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :])
                        )
                        @ self.L0_lesser_bta.stack[ie].blocks[k + 2, k + 1]
                        @ xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                        )
                    )

            reorder = self.permuted_sparsity.row[: self.tipsize]
            P2_lesser[reorder[:, None], reorder, ie] = tmp[:, :]

            # P2 greater

            tmp = (
                -1j
                * xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                @ self.L0_greater_bta.stack[ie].blocks[0, 0]
                @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
            )
            for k in range(self.arrow_num_blocks):
                tmp += (
                    -1j
                    * xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_greater_bta.stack[ie].blocks[k + 1, 0]
                    @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
                )
                tmp += (
                    -1j
                    * xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                    @ self.L0_greater_bta.stack[ie].blocks[0, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )

                tmp += (
                    -1j
                    * xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_greater_bta.stack[ie].blocks[k + 1, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )
                if k < self.arrow_num_blocks - 1:
                    tmp += (
                        -1j
                        * xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :])
                        )
                        @ self.L0_greater_bta.stack[ie].blocks[k + 1, k + 2]
                        @ xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :].T.conj())
                        )
                    )
                    tmp += (
                        -1j
                        * xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :])
                        )
                        @ self.L0_greater_bta.stack[ie].blocks[k + 2, k + 1]
                        @ xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                        )
                    )

            reorder = self.permuted_sparsity.row[: self.tipsize]
            P2_greater[reorder[:, None], reorder, ie] = tmp[:, :]

            # extract Gamma from upper-arrow block of L = A^{-1} @ L0, and Gamma_ijk := L_iijk
            # L_01 = A_00 @ L0_01 + A_01 @ L0_11

            # tmp2 = xp.zeros(
            #     (self.tipsize, self.blocksize, self.num_blocks), dtype=xp.complex128
            # )
            # for k in range(self.num_blocks):
            #     tmp2[:, :, k] += (
            #         xp.transpose(xp.flip(X_arrow_tip_block_serinv))
            #         @ self.L0mat.stack[ie].blocks[0, k + 1]
            #     )
            #     tmp2[:, :, k] += (
            #         xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
            #         @ self.L0mat.stack[ie].blocks[k + 1, k + 1]
            #     )
            #     if k > 0:
            #         tmp2[:, :, k] += (
            #             xp.transpose(
            #                 xp.flip(X_arrow_right_blocks_serinv[-(k - 1) - 1, :, :])
            #             )
            #             @ self.L0mat.stack[ie].blocks[k, k + 1]
            #         )
            #     if k < self.num_blocks - 1:
            #         tmp2[:, :, k] += (
            #             xp.transpose(
            #                 xp.flip(X_arrow_right_blocks_serinv[-(k + 1) - 1, :, :])
            #             )
            #             @ self.L0mat.stack[ie].blocks[k + 2, k + 1]
            #         )

            # i = self.table[0, :self.tipsize]
            # j = self.table[0, self.tipsize:self.size]
            # k = self.table[1, self.tipsize:self.size]
            # P3[:, :, ie] = tmp2.reshape(
            #     (tmp2.shape[0], tmp2.shape[1] * tmp2.shape[2])
            # )

            # for row in range(self.tipsize):
            #     i = self.table[0, row]
            #     for ib in range(self.num_blocks):
            #         for ic in range(self.blocksize):
            #             col = ib * self.blocksize + ic + self.tipsize

            #             if col < self.size:
            #                 j = self.table[0, col]
            #                 k = self.table[1, col]

            #             P3[self.table[0, :], j, k, ie] = tmp2[:, ic, ib]
        finish_time = time.time()
        print(
            " rank ",
            comm.rank,
            "solve time=",
            finish_time - start_time,
            flush=True,
        )
        return P2, P2_lesser, P2_greater
