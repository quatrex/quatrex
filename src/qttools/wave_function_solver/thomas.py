# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes our Thomas algorithm based wave function solver."""

from functools import partial

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.kernels import linalg
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import (
    MATRIX_DTYPES,
    MATRIX_PROPERTIES,
    WFSolver,
)

if xp.__name__ == "cupy":
    from cupyx.cusparse import sparseToDense as _densify
else:

    def _densify(a: sparse.csr_matrix) -> NDArray:
        """Converts a sparse matrix to a dense array."""
        return a.toarray()


profiler = Profiler()


class Thomas(WFSolver):
    """Wave function solver using the block Thomas algorithm.

    `analyze` discovers the contiguous block-tridiagonal structure from
    the sparsity graph of `a`. Because block Thomas couples forward
    elimination with the right-hand side, `factorize` binds `a` without
    performing a standalone numerical factorization, and `solve`
    executes forward elimination and backward substitution.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        `xp.dtype("complex128")`.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is `"general"`.
    matrix_view : str, optional
        Sparsity view of the system matrix (`"full"` for general
        matrices, `"upper"` for symmetric/Hermitian matrices). Default
        is `"full"`.
    comm : _SubCommunicator, optional
        Communicator (only single-rank supported).
    local_rows : tuple[int, int], optional
        Local row range (only single-rank supported).
    overwrite_b : bool, optional
        Whether to overwrite `b` in-place during `solve`. Default is
        `False`. If `False`, a copy of `b` is made before solving so the
        caller's array remains unchanged; if `True`, `b` is modified
        in-place and its original contents are lost.

    """

    supports_analysis: bool = True
    supports_factorization: bool = False
    supports_distributed: bool = False
    preferred_format: str = "csr"
    valid_dtypes: tuple[xp.dtype, ...] = MATRIX_DTYPES
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full", "upper")

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
        overwrite_b: bool = False,
    ) -> None:
        """Initializes the Thomas solver."""
        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        if self.matrix_property.startswith("symmetric") and xp.issubdtype(
            self.matrix_dtype, xp.complexfloating
        ):
            raise ValueError(
                f"Thomas solver does not support complex non-Hermitian "
                f"property '{self.matrix_property}'."
            )

        symmetric = self.matrix_property != "general"
        if self.matrix_view == "full" and symmetric:
            raise ValueError(
                "Invalid matrix_view: 'full' is not valid for symmetric or "
                "Hermitian matrices in Thomas solver. Use 'upper' instead."
            )
        if self.matrix_view == "upper" and not symmetric:
            raise ValueError(
                "Invalid matrix_view: 'upper' is only valid for symmetric or "
                "Hermitian matrices."
            )

        self.symmetric = symmetric
        self._overwrite_b = overwrite_b
        self._block_slices: list[slice] | None = None
        self._a: sparse.csr_matrix | None = None

    def _get_block(self, a: sparse.csr_matrix, row: int, col: int) -> NDArray:
        """Extracts a dense block from the sparse matrix.

        Parameters
        ----------
        a : sparse.csr_matrix
            The sparse system matrix.
        row : int
            The block row index.
        col : int
            The block column index.

        Returns
        -------
        NDArray
            The extracted dense block.

        """
        if self.symmetric and col < row:
            return self._get_block(a, row=col, col=row).conj().T

        block = _densify(a[self._block_slices[row], self._block_slices[col]])

        # Special case for diagonal blocks if symmetry.
        if self.symmetric and (col == row):
            block += block.conj().T
            xp.fill_diagonal(block, block.diagonal() / 2)

        return block

    @profiler.profile("Thomas: analysis", level="default")
    def _analyze(self, a: sparse.csr_matrix) -> None:
        """Finds the contiguous block-tridiagonal structure of `a`.

        This traverses the graph of the sparse matrix to find connected
        components. The blocks are contiguous and with variable size.

        Parameters
        ----------
        a : sparse.csr_matrix
            The sparse system matrix.

        """
        if not sparse.isspmatrix_csr(a):
            raise ValueError(
                f"Thomas solver requires a CSR matrix, got {type(a).__name__}."
            )

        n = a.shape[0]

        self._block_slices = []

        visited_max = -1
        frontier_max = 0

        while frontier_max > visited_max:
            start = visited_max + 1
            stop = frontier_max + 1

            self._block_slices.append(slice(start, stop))

            next_max = frontier_max
            for node in range(start, stop):
                row_start = a.indptr[node]
                row_stop = a.indptr[node + 1]
                if row_stop > row_start:
                    row_max = int(a.indices[row_stop - 1])
                    next_max = max(next_max, row_max)

            visited_max = frontier_max
            frontier_max = min(next_max, n - 1)

        if len(self._block_slices) > 1:
            self._block_slices[1] = slice(
                self._block_slices[0].start, self._block_slices[1].stop
            )
            self._block_slices.pop(0)

    def _factorize(self, a: sparse.csr_matrix) -> None:
        """Binds the system matrix for subsequent solves."""
        if not sparse.isspmatrix_csr(a):
            raise ValueError(
                f"Thomas solver requires a CSR matrix, got {type(a).__name__}."
            )
        self._a = a

    @profiler.profile("Thomas: forward elimination", level="default")
    def _forward_elimination(self, a: sparse.csr_matrix, b: NDArray) -> list[NDArray]:
        """Runs the forward elimination phase of the block Thomas
        algorithm.

        Parameters
        ----------
        a : sparse.csr_matrix
            The sparse system matrix.
        b : NDArray
            The right-hand side vector or matrix (modified in-place).

        Returns
        -------
        list[NDArray]
            The Schur complements calculated during the forward
            elimination phase.

        """

        num_blocks = len(self._block_slices)
        schur_complements = []
        a_ = partial(self._get_block, a)

        # First block.
        a_00_inv = linalg.inv(a_(0, 0))

        xp.matmul(
            a_00_inv,
            b[self._block_slices[0]],
            out=b[self._block_slices[0]],
        )

        if num_blocks > 1:
            schur_complements.append(a_00_inv @ a_(0, 1))

        # Forward elimination for the remaining blocks.
        for i in range(1, num_blocks):
            a_10 = a_(i, i - 1)
            a_00_inv = linalg.inv(a_(i, i) - a_10 @ schur_complements[i - 1])

            xp.matmul(
                a_00_inv,
                b[self._block_slices[i]] - a_10 @ b[self._block_slices[i - 1]],
                out=b[self._block_slices[i]],
            )

            # Store the Schur complement for the next block.
            # The last block is not needed.
            if i < num_blocks - 1:
                schur_complements.append(a_00_inv @ a_(i, i + 1))

        return schur_complements

    @profiler.profile("Thomas: backward substitution", level="default")
    def _backward_substitution(
        self, schur_complements: list[NDArray], b: NDArray
    ) -> None:
        """Runs the backward substitution phase of the block Thomas
        algorithm.

        Parameters
        ----------
        schur_complements : list[NDArray]
            The Schur complements calculated during the forward
            elimination phase.
        b : NDArray
            The right-hand side vector or matrix (modified in-place).

        """
        for i in range(len(self._block_slices) - 2, -1, -1):
            b[self._block_slices[i]] -= (
                schur_complements[i] @ b[self._block_slices[i + 1]]
            )

    @profiler.profile("Thomas: solve", level="default")
    def _solve(self, b: NDArray) -> NDArray:
        """Solves `a @ x = b` using the block Thomas algorithm."""
        if self._a.shape[0] != b.shape[0]:
            raise ValueError("Dimension mismatch between a and b.")

        b_shape = b.shape
        if not self._overwrite_b:
            b = b.copy()

        b_2d = b.reshape(-1, 1) if b.ndim == 1 else b
        schur_complements = self._forward_elimination(self._a, b_2d)
        self._backward_substitution(schur_complements, b_2d)

        return b_2d.reshape(b_shape)

    def _reset(self) -> None:
        """Clears cached block slices and matrix reference."""
        self._block_slices = None
        self._a = None
