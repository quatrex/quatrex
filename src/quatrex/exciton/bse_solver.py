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
from qttools.utils.mpi_utils import distributed_load, get_local_slice
from quatrex.core.config import QuatrexConfig
from quatrex.core.subsystem import SubsystemSolver
from quatrex.coulomb_screening.polarization import hilbert_transform
from quatrex.device import SCBADevice
from quatrex.device.inputs import _sum_operator, load_matrices
from quatrex.exciton.pair_interactions import (
    lookup_positions,
    onebody_lookup,
    pair_basis_sparsity,
    pair_basis_to_onebody_basis,
    row_extents,
    smallest_block_size,
)

profiler = Profiler()


COULOMB_CONSTANT = 14.399645  # eV Å, e^2 / (4 pi epsilon_0)
"""The Coulomb constant in eV Å."""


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


def _full_data(matrix: DSDBSparse, gather: bool = False) -> NDArray:
    """Returns the data of all the non-zero elements of a matrix.

    This matches the ordering of `_full_elements`. With symmetric
    storage, the data of the mirrored elements is reconstructed from
    the symmetry of the matrix, otherwise the data is returned as is.

    Parameters
    ----------
    matrix : DSDBSparse
        The matrix.
    gather : bool, optional
        Whether to gather the elements of all the ranks. The matrix has
        to be in nnz distribution for this, where a rank only has a
        section of the elements.

    Returns
    -------
    NDArray
        The data of all the non-zero elements along the last axis.

    """
    data = matrix.data
    if gather and comm.stack.size > 1:
        if matrix.distribution_state != "nnz":
            raise ValueError("The elements can only be gathered in nnz distribution.")
        data = comm.stack.all_gather_v(data, axis=-1)
    if matrix.symmetry is None:
        return data
    mirrored = xp.asarray(matrix.rows != matrix.cols)
    return xp.concatenate(
        (data, symmetry_ops[matrix.symmetry](data[..., mirrored])),
        axis=-1,
    )


def _local_stack_indices(matrix: DSDBSparse) -> np.ndarray:
    """Returns the global stack indices of the local stack of a matrix.

    Parameters
    ----------
    matrix : DSDBSparse
        The matrix.

    Returns
    -------
    np.ndarray
        The indices of the local energies among all the energies.

    """
    offsets = np.asarray(get_host(matrix.stack_section_offsets))
    return np.arange(int(offsets[comm.stack.rank]), int(offsets[comm.stack.rank + 1]))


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


def _copy_boundary_blocks(a: NDArray, block_offsets: NDArray) -> None:
    """Replaces the boundary blocks of a matrix by the inner ones.

    The blocks of the first block row and column are set to the blocks
    of the second, shifted by one block along the diagonal, and those of
    the last block row and column to the ones of the second to last. The
    blocks in the two off-diagonal corners are kept. The correction
    keeps a matrix hermitian or skew-hermitian.

    Parameters
    ----------
    a : NDArray
        The dense matrix, modified in place.
    block_offsets : NDArray
        The offsets of the blocks, which must all have the same size.

    """
    sizes = np.diff(np.asarray(get_host(block_offsets)))
    if sizes.size < 3 or np.any(sizes != sizes[0]):
        raise ValueError(
            "Copying the boundary blocks needs at least three blocks of the "
            f"same size, got block sizes {sizes.tolist()}."
        )
    s = int(sizes[0])
    # The first block row and column.
    a[:s, :-s] = a[s : 2 * s, s:]
    a[:-s, :s] = a[s:, s : 2 * s]
    # The last block row and column.
    a[-s:, s:] = a[-2 * s : -s, :-s]
    a[s:, -s:] = a[:-s, -2 * s : -s]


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
        spin_deg: int = 2,
    ) -> None:
        # NOTE: The pair basis and the kernel are built for a single
        # k-point, so the solver stops before anything is allocated.
        if any(k > 1 for k in config.device.kpoint_grid):
            message = (
                "The BSE (exciton) solver does not support k-points, but the "
                f"k-point grid is {tuple(config.device.kpoint_grid)}. Set "
                "`scba.exciton = false` or use `device.kpoint_grid = [1, 1, 1]`."
            )
            if comm.rank == 0:
                print(f"WARNING: {message}", flush=True)
            raise NotImplementedError(message)

        super().__init__(config, device, energies)
        self.spin_deg = spin_deg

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
        """Takes the bare Coulomb matrix from the device.

        The Coulomb matrix of the device has the sparsity pattern of
        the single-particle matrices. Truncating the bare interaction
        makes it indefinite, which leads to unphysical poles of the
        response. The bare interaction only couples the diagonal pairs,
        whose block of the kernel is dense anyway. It can therefore be
        kept at its full range, independently of the pair basis.

        """
        self.coulomb_matrix = self.device.coulomb_matrix
        self.long_range_coulomb = None
        if self.config.exciton.long_range_coulomb:
            self.long_range_coulomb = self._load_long_range_coulomb()

    def _load_long_range_coulomb(self) -> NDArray:
        """Loads the bare Coulomb matrix without any truncation.

        Returns
        -------
        NDArray
            The dense bare Coulomb matrix of the device, with all the
            neighbor cells of the input file.

        """
        if any(k > 1 for k in self.config.device.kpoint_grid):
            raise NotImplementedError(
                "The long-range Coulomb interaction of the exciton solver "
                "does not support k-points."
            )
        if self.config.device.construct_from_unit_cell:
            coulomb = self._expand_unit_cell_coulomb()
        else:
            config = self.config.model_copy(deep=True)
            config.device.neighbor_cell_cutoff = None
            matrix_dict = load_matrices(config, "coulomb_matrix")
            coulomb = get_host(_sum_operator(matrix_dict).toarray())
        coulomb = np.asarray(coulomb, dtype=self.dtype)
        coulomb = (coulomb + coulomb.conj().T) / 2
        coulomb /= self.config.coulomb_screening.epsilon_r

        # The long-range interaction has to match the one of the device
        # on the sparsity pattern of the latter.
        V = self.coulomb_matrix
        rows, cols = _full_elements(V)
        device_data = np.asarray(get_host(_full_data(V))).reshape(-1, rows.size)[0]
        if not np.allclose(coulomb[rows, cols], device_data):
            raise ValueError(
                "The long-range Coulomb matrix does not match the Coulomb "
                "matrix of the device."
            )
        return xp.asarray(coulomb)

    def _expand_unit_cell_coulomb(self) -> np.ndarray:
        """Expands the Coulomb matrix of the unit cell to the device.

        The orbitals of the device are ordered unit cell by unit cell
        along the transport direction. All the neighbor cells of the
        input file are kept.

        Returns
        -------
        np.ndarray
            The dense Coulomb matrix of the device.

        """
        matrix_dict = distributed_load(self.config.input_dir / "coulomb_matrix.h5")
        transport_ind = "abc".index(self.config.device.transport_direction)
        num_orbitals = matrix_dict[(0, 0, 0)].shape[0]
        num_cells, remainder = divmod(self.num_sites, num_orbitals)
        if remainder != 0:
            raise ValueError(
                "The Coulomb matrix of the unit cell does not match the device."
            )
        coulomb = np.zeros((self.num_sites, self.num_sites), dtype=np.complex128)
        for coord, block in matrix_dict.items():
            block = block.toarray() if sps.issparse(block) else np.asarray(block)
            shift = coord[transport_ind]
            # NOTE: The periodic images in the transverse directions
            # are summed up.
            for cell in range(max(0, -shift), min(num_cells, num_cells - shift)):
                rows = slice(cell * num_orbitals, (cell + 1) * num_orbitals)
                cols = slice(
                    (cell + shift) * num_orbitals, (cell + shift + 1) * num_orbitals
                )
                coulomb[rows, cols] += block
        return coulomb

    def _dense_bare_coulomb(self) -> NDArray:
        """Returns the dense bare interaction of the diagonal pairs."""
        if self.long_range_coulomb is not None:
            return xp.asarray(self.long_range_coulomb, dtype=self.dtype)
        V = self.coulomb_matrix
        v = xp.zeros((self.num_sites, self.num_sites), dtype=self.dtype)
        rows, cols = _full_elements(V)
        v[rows, cols] = xp.asarray(_full_data(V)).reshape(-1, rows.size)[0]
        return v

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
        if comm.block.size > 1:
            raise NotImplementedError(
                "The exciton solver does not support a block-distributed device."
            )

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
        # The retarded response at the local exciton energies, which is
        # kept for the outputs, see `gather_response`.
        self.p2_retarded = P2

        if out is not None:
            # The screened interaction is W = V + V @ chi @ V with the
            # bare interaction V and the response of both spins,
            # chi = spin_deg * P2, so that its lesser and greater parts
            # are V @ chi @ V^dagger.
            v = self._dense_bare_coulomb()

            w_lesser, w_greater = out

            if comm.rank == 0:
                print(" Computing W...", flush=True)

            # The local exciton energies.
            num_local = P2_lesser.shape[-1]
            values = []
            for w, P2_w in ((w_lesser, P2_lesser), (w_greater, P2_greater)):
                local = xp.empty((num_local, w.rows.size), dtype=self.dtype)
                for ie in range(num_local):
                    tmp = self.spin_deg * (v @ P2_w[:, :, ie] @ v.conj().T)
                    # NOTE: The full skew-hermitian part. Its real part
                    # is antisymmetric and only vanishes for a symmetric
                    # Green's function, i.e. a real Hamiltonian.
                    tmp = _skew_hermitian_part(tmp)
                    if self.config.exciton.copy_boundary_blocks:
                        # NOTE: Without open boundary conditions, the
                        # polarization of the leads is missing near the
                        # ends of the device.
                        _copy_boundary_blocks(tmp, w.block_offsets)
                    local[ie] = tmp[w.rows, w.cols]
                values.append(local)

            # NOTE: The exciton energies are the first energies of the
            # screened interaction, but the two are distributed
            # differently over the ranks: A rank does in general not
            # have the screened interaction at its exciton energies.
            if comm.stack.size > 1:
                values = [comm.stack.all_gather_v(local, axis=0) for local in values]

            for w, value in zip((w_lesser, w_greater), values):
                if w.distribution_state != "stack":
                    w.dtranspose(discard=True)
                energies = _local_stack_indices(w)
                filled = energies < self.num_E
                # NOTE: Only the exciton energies are filled in. The
                # data of the output matrices is not initialized when
                # it is allocated, so the other energies are zeroed.
                data = xp.zeros_like(w.data)
                data[: int(filled.sum())] = value[energies[filled]]
                w.data = data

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

    def gather_response(self) -> NDArray:
        r"""Gathers the retarded two-point response of the last solve.

        This is the tip of the two-particle correlation function,

        $$
        P^R_{ij}(\omega) = L^R_{(ii),(jj)}(\omega),
        $$

        the density response of one spin to a potential: The density
        response of the electrons is
        $\chi^R = n_\mathrm{spin} P^R$.

        Returns
        -------
        NDArray
            The response at all the exciton energies, with shape
            `(num_energies, num_sites, num_sites)`.

        """
        response = xp.ascontiguousarray(xp.moveaxis(self.p2_retarded, -1, 0))
        if comm.stack.size > 1:
            response = comm.stack.all_gather_v(response, axis=0)
        return response

    def compute_polarizability(self, positions: NDArray) -> NDArray:
        r"""Computes the dynamical polarizability from the last solve.

        The dipole induced by an electric field
        $\mathbf{E}(\omega)$ is
        $\mathbf{d} = 4 \pi \varepsilon_0 \, \alpha \, \mathbf{E}$
        with

        $$
        \alpha_{ab}(\omega) = -\frac{e^2}{4 \pi \varepsilon_0}
            \sum_{ij} r^a_i \, \chi^R_{ij}(\omega) \, r^b_j, \qquad
        \chi^R = n_\mathrm{spin} P^R.
        $$

        Its imaginary part is the absorption of the device: With the
        volume $\Omega$, the imaginary part of the macroscopic
        dielectric function is
        $\varepsilon_2 = 4 \pi \, \mathrm{Im} \, \alpha / \Omega$.

        Parameters
        ----------
        positions : NDArray
            The positions of the orbitals in Å, with shape
            `(num_sites, 3)`.

        Returns
        -------
        NDArray
            The polarizability in Å^3 at all the exciton energies, with
            shape `(num_energies, 3, 3)`.

        """
        positions = xp.asarray(positions, dtype=float)
        # NOTE: The response conserves the charge, so that the origin
        # does not matter. Centering avoids the cancellation of large
        # numbers.
        positions = positions - positions.mean(axis=0)
        polarizability = (
            -COULOMB_CONSTANT
            * self.spin_deg
            * xp.einsum("ia,ije,jb->eab", positions, self.p2_retarded, positions)
        )
        polarizability = xp.ascontiguousarray(polarizability)
        if comm.stack.size > 1:
            polarizability = comm.stack.all_gather_v(polarizability, axis=0)
        return polarizability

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
        energies = get_host(energies)
        weights = np.zeros(energies.size)
        weights[1:] = (energies[1] - energies[0]) / energies[1:]

        # NOTE: A rank has a section of the energies, the integral is
        # the sum over all the ranks.
        for w in (w_lesser, w_greater):
            if w.distribution_state != "stack":
                raise ValueError(
                    "The screened interaction has to be in stack distribution."
                )
        weights = xp.asarray(weights[_local_stack_indices(w_greater)])
        difference = _full_data(w_greater) - _full_data(w_lesser)
        integral = xp.tensordot(weights, difference, axes=(0, 0))
        del difference
        if comm.stack.size > 1:
            local_integral = xp.ascontiguousarray(integral)
            integral = xp.empty_like(local_integral)
            comm.stack.all_reduce(local_integral, integral)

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

        W = screened_coulomb_matrix
        kernel_terms = self.config.exciton.kernel_terms

        self.kernel_bta = sps.lil_array(
            (self.size, self.size),
            dtype=self.dtype,
        )
        if "exchange" in kernel_terms:
            # The bare interaction couples all the diagonal pairs.
            sites = np.arange(self.num_sites)
            tip = self._pair_index(sites, sites)
            self.kernel_bta[tip[:, None], tip[None, :]] = -self.spin_deg * get_host(
                self._dense_bare_coulomb()
            )

        if "direct" in kernel_terms:
            # The screened attraction is diagonal in the pair basis.
            rows = self._pair_index(*_full_elements(W))
            self.kernel_bta[rows, rows] += get_host(_full_data(W)).reshape(
                -1, rows.size
            )[0]

        # NOTE: The kernel is real, K = spin_deg * V - W. With the
        # polarization P = spin_deg * L0 on the diagonal pairs,
        # I - L0 @ K reduces to the RPA I - P @ V without W.
        self.kernel_bta *= -1
        self.kernel_bta = sparse.csr_matrix(self.kernel_bta)

    def _broadening_weights(
        self, energies: NDArray, step_E: int = 1
    ) -> tuple[NDArray, NDArray] | None:
        """Computes the weights that broaden the retarded L0.

        The retarded L0 is analytic in the upper half plane, so that
        shifting the energy by $i \\eta$ is a convolution with a
        Lorentzian,

        $$
        L^{0,R}(\\omega + i \\eta) = \\frac{1}{\\pi} \\int d\\omega' \\,
            \\frac{\\eta}{(\\omega - \\omega')^2 + \\eta^2} \\,
            L^{0,R}(\\omega').
        $$

        The negative energies follow from
        $L^{0,R}(-\\omega) = L^{0,R}(\\omega)^*$. The weights are
        normalized on the grid, so that a broadening far below the
        energy spacing leaves L0 as it is.

        Parameters
        ----------
        energies : NDArray
            The equally spaced electron energies.
        step_E : int, optional
            The step of the exciton energies on the grid.

        Returns
        -------
        tuple[NDArray, NDArray] | None
            The weights of the retarded L0 and of its conjugate, for
            each exciton energy. None without a broadening.

        """
        eta = self.config.exciton.eta
        if eta == 0:
            return None
        energies = get_host(energies)
        omega = energies - energies[0]
        target = omega[: self.num_E * step_E : step_E, None]
        positive = eta / ((target - omega) ** 2 + eta**2)
        # NOTE: The zero energy is part of the positive energies.
        negative = eta / ((target + omega) ** 2 + eta**2)
        negative[:, 0] = 0.0
        norm = positive.sum(axis=1, keepdims=True) + negative.sum(axis=1, keepdims=True)
        return xp.asarray(positive / norm), xp.asarray(negative / norm)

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
        # NOTE: The pair propagators are overwritten below, so that their
        # data does not have to be communicated.
        if self.L0_lesser_bta.distribution_state == "stack":
            self.L0_lesser_bta.dtranspose(discard=True)
            self.L0_greater_bta.dtranspose(discard=True)
            self.L0_r_bta.dtranspose(discard=True)

        if GG.distribution_state == "stack":
            GG.dtranspose()

        if GL.distribution_state == "stack":
            GL.dtranspose()

        if comm.rank == 0:
            print("  Calculating L0 BTA...", flush=True)
        start_time = time.time()

        # NOTE: In nnz distribution, a rank has all the energies of a
        # section of the elements. L0 is computed for the local section
        # of the pair matrix, which needs single-particle elements of
        # other ranks. The single-particle matrices are much smaller
        # than L0, so they are gathered as a whole.
        gg = _full_data(GG, gather=True)
        gl = _full_data(GL, gather=True)
        G_nen = gg.shape[0]

        # NOTE: L0 is the pair propagator of one spin. The spin degeneracy
        # is in the kernel and in the screened interaction instead,
        # since the screened part of the kernel does not couple the
        # spins.
        energy_step = G_energies[1] - G_energies[0]
        prefactor = (
            -1j / (2 * np.pi) * energy_step
        )  # only works for equispaced energies
        broadening = self._broadening_weights(G_energies, step_E)

        n = 2 * G_nen - 1

        GG_fft = xp.fft.fftn(gg, (n,), axes=(0,))
        GL_fft = xp.fft.fftn(gl[::-1], (n,), axes=(0,))
        del gg, gl

        # The local section of the elements of the pair matrix.
        offsets = get_host(self.L0_greater_bta.nnz_section_offsets)
        first = int(offsets[comm.stack.rank])
        local_nnz = int(offsets[comm.stack.rank + 1]) - first

        for start in range(0, local_nnz, batch_size):
            end = min(start + batch_size, local_nnz)
            batch = slice(start, end)
            pairs = slice(first + start, first + end)

            L_t = xp.multiply(
                GG_fft[:, self.ik_bta[pairs]], GL_fft[:, self.Lj_bta[pairs]]
            )

            LG = prefactor * xp.fft.ifftn(L_t, axes=(0,))
            self.L0_greater_bta.data[..., batch] = LG[
                G_nen - 1 : G_nen - 1 + self.num_E * step_E : step_E
            ]

            self.L0_lesser_bta.data[..., batch] = -LG[
                -G_nen : -G_nen - self.num_E * step_E : -step_E
            ].conj()

            # The hermitian part of the retarded L0 follows from the
            # Kramers-Kronig relation. The principal value integral
            # runs over all the energies, not only the exciton ones.
            difference = LG[G_nen - 1 :] + LG[G_nen - 1 :: -1].conj()
            # NOTE: The retarded L0 is the sum of its hermitian and its
            # skew-hermitian part, as matrices in the pair basis. These
            # are not aligned to the complex axes.
            retarded = difference / 2
            if self.config.exciton.include_hermitian_part:
                retarded += (
                    1j
                    * energy_step
                    / (2 * np.pi)
                    * hilbert_transform(difference, G_energies)
                )
            del difference

            if broadening is None:
                self.L0_r_bta.data[..., batch] = retarded[
                    : self.num_E * step_E : step_E
                ]
                continue

            # The retarded L0 at the energies shifted by i * eta.
            positive, negative = broadening
            self.L0_r_bta.data[..., batch] = xp.tensordot(
                positive, retarded, axes=(1, 0)
            ) + xp.tensordot(negative, retarded.conj(), axes=(1, 0))
            del retarded

            # NOTE: The lesser and greater L0 are broadened in the same
            # way, so that their difference stays twice the
            # skew-hermitian part of the retarded L0. Otherwise, an
            # exciton below the gap is in the retarded response only.
            # The negative energies follow from
            # L0^>(-w) = -L0^<(w)^* and L0^<(-w) = -L0^>(w)^*.
            greater = LG[G_nen - 1 :]
            lesser = -LG[G_nen - 1 :: -1].conj()
            self.L0_greater_bta.data[..., batch] = xp.tensordot(
                positive, greater, axes=(1, 0)
            ) - xp.tensordot(negative, lesser.conj(), axes=(1, 0))
            self.L0_lesser_bta.data[..., batch] = xp.tensordot(
                positive, lesser, axes=(1, 0)
            ) - xp.tensordot(negative, greater.conj(), axes=(1, 0))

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
            # extract P2 from the tip of BTA matrix L =  A^{-1} @ L0, and P2 := L_tip

            tmp = (
                xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                @ self.L0_r_bta.stack[ie].blocks[0, 0]
            )
            for k in range(self.arrow_num_blocks):
                tmp += (
                    xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_r_bta.stack[ie].blocks[k + 1, 0]
                )

            reorder = self.permuted_sparsity.row[: self.tipsize]
            P2[reorder[:, None], reorder, ie] = tmp[:, :]

            # P2 lesser

            tmp = (
                xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                @ self.L0_lesser_bta.stack[ie].blocks[0, 0]
                @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
            )
            for k in range(self.arrow_num_blocks):
                tmp += (
                    xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_lesser_bta.stack[ie].blocks[k + 1, 0]
                    @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
                )
                tmp += (
                    xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                    @ self.L0_lesser_bta.stack[ie].blocks[0, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )

                tmp += (
                    xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_lesser_bta.stack[ie].blocks[k + 1, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )
                if k < self.arrow_num_blocks - 1:
                    tmp += (
                        xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                        @ self.L0_lesser_bta.stack[ie].blocks[k + 1, k + 2]
                        @ xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :].T.conj())
                        )
                    )
                    tmp += (
                        xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :]))
                        @ self.L0_lesser_bta.stack[ie].blocks[k + 2, k + 1]
                        @ xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                        )
                    )

            reorder = self.permuted_sparsity.row[: self.tipsize]
            P2_lesser[reorder[:, None], reorder, ie] = tmp[:, :]

            # P2 greater

            tmp = (
                xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                @ self.L0_greater_bta.stack[ie].blocks[0, 0]
                @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
            )
            for k in range(self.arrow_num_blocks):
                tmp += (
                    xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_greater_bta.stack[ie].blocks[k + 1, 0]
                    @ xp.transpose(xp.flip(X_arrow_tip_block_serinv.T.conj()))
                )
                tmp += (
                    xp.transpose(xp.flip(X_arrow_tip_block_serinv))
                    @ self.L0_greater_bta.stack[ie].blocks[0, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )

                tmp += (
                    xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                    @ self.L0_greater_bta.stack[ie].blocks[k + 1, k + 1]
                    @ xp.transpose(
                        xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :].T.conj())
                    )
                )
                if k < self.arrow_num_blocks - 1:
                    tmp += (
                        xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 1, :, :]))
                        @ self.L0_greater_bta.stack[ie].blocks[k + 1, k + 2]
                        @ xp.transpose(
                            xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :].T.conj())
                        )
                    )
                    tmp += (
                        xp.transpose(xp.flip(X_arrow_right_blocks_serinv[-k - 2, :, :]))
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
