# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the PETSc wave function solver."""

from __future__ import annotations

# NOTE: petsc4py does not provide a direct way to access the
# underlying PETSc C library, so we use ctypes to load it manually.
# Specifically, we want to access the `MatSetPreallocationCOO` and
# `MatSetValuesCOO` functions, which allow us to set up a matrix in
# COO format directly on the GPU. Other construction methods (e.g.,
# `MatSetValues`) would require transferring the matrix to the CPU
# first, and then back to the GPU, which is not so nice. Same story
# for `MatCreateXXXAIJWithArrays`.
import ctypes
import os
import warnings

from qttools.utils.gpu_utils import get_array_module_name

try:

    import petsc4py
    from petsc4py import PETSc as petsc

    petsc_matrix_properties = {
        "symmetric_positive_definite": petsc.Mat.Option.SPD,
        "symmetric_indefinite": petsc.Mat.Option.SYMMETRIC,
        "hermitian_positive_definite": petsc.Mat.Option.SPD,
        "hermitian_indefinite": petsc.Mat.Option.HERMITIAN,
        "general": None,
    }

    # The get_config() function ignores environment variables but the
    # actual `from petsc4py import PETSc` import logic does not.
    petsc4py_config = petsc4py.get_config()
    petsc_dir = os.environ.get("PETSC_DIR", petsc4py_config.get("PETSC_DIR", None))
    petsc_arch = os.environ.get("PETSC_ARCH", petsc4py_config.get("PETSC_ARCH", None))

    try:
        libpetsc = ctypes.CDLL(f"{petsc_dir}/{petsc_arch}/lib/libpetsc.so")
    except OSError:
        # If the PETSc library is not found, we can try to load it from
        # the system library path. This may work if PETSc was installed
        # system-wide or via a package manager.
        print(
            f"Could not load PETSc library from {petsc_dir}/{petsc_arch}. "
            f"Trying to load from system library path."
        )
        libpetsc = ctypes.CDLL("libpetsc.so")

    libpetsc.MatSetPreallocationCOO.argtypes = [
        ctypes.c_void_p,  # Mat A
        ctypes.c_longlong,  # PetscCount ncoo
        ctypes.c_void_p,  # PetscInt coo_i[]
        ctypes.c_void_p,  # PetscInt coo_j[]
    ]
    libpetsc.MatSetPreallocationCOO.restype = ctypes.c_int  # PetscErrorCode

    libpetsc.MatSetValuesCOO.argtypes = [
        ctypes.c_void_p,  # Mat A
        ctypes.c_void_p,  # const PetscScalar coo_v[]
        ctypes.c_int,  # InsertMode imode
    ]
    libpetsc.MatSetValuesCOO.restype = ctypes.c_int  # PetscErrorCode

    # NOTE: To have a copy-free allocation of the rhs and the solution
    # vector on the GPU, we need to use another PETSc function that is
    # not exposed in petsc4py.
    libpetsc.MatSeqDenseSetPreallocation.argtypes = [
        ctypes.c_void_p,  # Mat B
        ctypes.c_void_p,  # PetscScalar data[]
    ]
    libpetsc.MatSeqDenseSetPreallocation.restype = ctypes.c_int  # PetscErrorCode

    libpetsc.MatMPIDenseSetPreallocation.argtypes = [
        ctypes.c_void_p,  # Mat B
        ctypes.c_void_p,  # PetscScalar *data
    ]
    libpetsc.MatMPIDenseSetPreallocation.restype = ctypes.c_int  # PetscErrorCode

    petsc_available = True


except (ImportError, OSError):
    petsc_available = False

import numpy as np

from qttools import NDArray, sparse, xp
from qttools.comm import comm as quatrex_comm
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import MATRIX_PROPERTIES, SolverState, WFSolver

profiler = Profiler()

_ALLOWED_KSP_TYPES = {"preonly"}
_ALLOWED_PC_TYPES = {"lu"}

DEFAULT_PETSC_OPTIONS = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "superlu_dist",
}


def _get_data_pointer(arr: NDArray) -> ctypes.c_void_p:
    """Returns a ctypes pointer to the data of an array.

    This function handles both CuPy and NumPy arrays, returning a
    ctypes pointer to the underlying data buffer.

    Parameters
    ----------
    arr : NDArray
        The array to get the data pointer from.

    Returns
    -------
    ctypes.c_void_p
        A ctypes pointer to the data of the array.

    """
    if type(arr).__module__ == "cupy":
        return ctypes.c_void_p(arr.data.ptr)

    return ctypes.c_void_p(arr.ctypes.data)


def _get_petsc_mat_type(distributed: bool, dense: bool) -> str:
    """Resolves PETSc matrix type based on the current configuration.

    Checks context in terms of distributed/sequential, dense/sparse, and
    GPU/CPU backend to return the appropriate PETSc matrix type string.

    Parameters
    ----------
    distributed : bool
        Whether the matrix is distributed.
    dense : bool
        Whether to return a dense matrix type. If `False`, a sparse
        matrix type will be returned.

    Returns
    -------
    str
        The PETSc matrix type string.

    """
    prefix = "mpi" if distributed else "seq"

    if dense:
        return prefix + "dense"

    if xp.__name__ != "cupy":
        return prefix + "aij"

    if xp.cuda.runtime.is_hip:
        return prefix + "aijhipsparse"

    return prefix + "aijcusparse"


class PETSc(WFSolver):
    """Wavefunction solver using PETSc for sparse direct solves.

    For distributed solves, the user must provide a communicator and the
    local row distribution `(start_row, end_row)`.

    Note that PETSc assumes that vectors always have a contiguous range
    of vector entries stored on each MPI rank. Rank 0 will always own
    the first `local_rows[1]` entries, rank 1 will own the next
    `local_rows[1] - local_rows[0]` entries, and so on. The user must
    ensure that the local row distribution is consistent with this
    assumption.

    Note
    ----
    petsc4py can be built against multiple different architectures. The
    specific PETSc architecture to be used at runtime can be set using
    the `PETSC_ARCH` environment variable.

    PETSc only accepts right-hand side arrays on the host. If the input
    array is a CuPy array, it will be transferred to the host before
    solving, and the solution will be transferred back to CuPy.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Must match PETSc's compiled
        `ScalarType`. Default is `xp.dtype("complex128")`.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is `"general"`.
    matrix_view : str, optional
        Sparsity view of the system matrix. PETSc only supports
        `"full"`. Default is `"full"`.
    comm : _SubCommunicator, optional
        The communicator for distributed solves. Must be provided
        together with `local_rows`.
    local_rows : tuple[int, int], optional
        Exclusive `(start_row, end_row)` range owned by this rank for
        distributed solves. Must be provided together with `comm`.
    petsc_options : dict, optional
        Dictionary of PETSc options merged on top of
        `DEFAULT_PETSC_OPTIONS`. This can be used to set options like
        the solver type, preconditioner, and tolerances. To select an
        external direct solver, something like `{"ksp_type": "preonly",
        "pc_type": "lu", "pc_factor_mat_solver_type": "superlu_dist"}`
        can be used. See the PETSc documentation for more details on
        available options.
    structurally_symmetric : bool, optional
        If `True`, marks the PETSc matrix as structurally symmetric
        (`MAT_STRUCTURALLY_SYMMETRIC`). Default is `False`.

    """

    supports_analysis: bool = False
    supports_factorization: bool = True
    supports_distributed: bool = True
    preferred_format: str = "csr"
    valid_dtypes: tuple[xp.dtype, ...] = (xp.dtype("float64"), xp.dtype("complex128"))
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full",)

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
        petsc_options: dict | None = None,
        structurally_symmetric: bool = False,
    ) -> None:
        """Initializes the PETSc solver."""
        if not petsc_available:
            raise ImportError(
                "petsc4py is not available. Please install it to use this solver."
            )

        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        if petsc.ScalarType != self.matrix_dtype:
            raise ValueError(
                f"Requested matrix dtype '{self.matrix_dtype}' does not match "
                f"the PETSc scalar type '{petsc.ScalarType}'. Please ensure "
                "that PETSc is compiled with a matching scalar type and/or set "
                "the `PETSC_ARCH` environment variable accordingly."
            )

        self._mpi_comm = comm._mpi_comm if self._distributed else petsc.COMM_SELF
        self._sparse_mat_type = _get_petsc_mat_type(self._distributed, dense=False)
        self._dense_mat_type = _get_petsc_mat_type(self._distributed, dense=True)
        self._mproperty = petsc_matrix_properties[self.matrix_property]
        self._structurally_symmetric = structurally_symmetric

        merged_options = DEFAULT_PETSC_OPTIONS.copy()
        if petsc_options:
            merged_options.update(petsc_options)

        # Reject non-direct KSP/PC options.
        if merged_options["ksp_type"] not in _ALLOWED_KSP_TYPES:
            raise ValueError(
                f"Iterative KSP type '{merged_options['ksp_type']}' is not "
                f"supported. Use one of {sorted(_ALLOWED_KSP_TYPES)}."
            )
        if merged_options["pc_type"] not in _ALLOWED_PC_TYPES:
            raise ValueError(
                f"PC type '{merged_options['pc_type']}' is not a direct solver. "
                f"Use one of {sorted(_ALLOWED_PC_TYPES)}."
            )

        self._mat_solver_type = merged_options.get("pc_factor_mat_solver_type")
        self._last_nrhs: int | None = None
        self._warned_index_upcast: set[str] = set()
        # NOTE: Object specific options are set using a prefix.
        prefix = f"qttools_{id(self)}_"
        self._options_prefix: str | None = prefix
        self._option_keys: tuple[str, ...] = tuple(merged_options.keys())
        self._ksp = petsc.KSP().create(comm=self._mpi_comm)
        self._ksp.setOptionsPrefix(prefix)
        options = petsc.Options(prefix)
        for key, value in merged_options.items():
            options.setValue(key, value)
        self._ksp.setFromOptions()
        self._matrix = None

    def _reset(self) -> None:
        """Resets the KSP and destroys the cached PETSc matrix."""
        self._last_nrhs = None
        if getattr(self, "_ksp", None) is not None:
            self._ksp.reset()
        if getattr(self, "_matrix", None) is not None:
            self._matrix.destroy()
            self._matrix = None

    def close(self) -> None:
        """Destroys all PETSc resources held by the solver."""
        self._last_nrhs = None
        if getattr(self, "_ksp", None) is not None:
            self._ksp.destroy()
            self._ksp = None
        if getattr(self, "_matrix", None) is not None:
            self._matrix.destroy()
            self._matrix = None
        if getattr(self, "_options_prefix", None) is not None:
            options = petsc.Options(self._options_prefix)
            for key in self._option_keys:
                options.delValue(key)
            self._options_prefix = None
            self._option_keys = ()
        self._state = SolverState.UNINITIALIZED

    def __del__(self) -> None:
        """Cleans up the PETSc solver."""
        self.close()

    def _create_petsc_csr(self, a: sparse.csr_matrix) -> petsc.Mat:
        """Creates a PETSc matrix from a CSR matrix.

        Parameters
        ----------
        a : sparse.csr_matrix
            The sparse matrix in CSR format to convert to a PETSc
            matrix.

        Returns
        -------
        petsc.Mat
            The PETSc matrix corresponding to the input CSR matrix.

        """
        # NOTE: We assume that the matrix is always square and in the
        # case of a distributed matrix, we partition the matrix along
        # the rows.
        petsc_int_dtype = xp.dtype(petsc.IntType)
        n_local, n = a.shape
        rows = xp.repeat(xp.arange(n_local, dtype=petsc_int_dtype), xp.diff(a.indptr))
        # NOTE: MatSetPreallocationCOO reorders coo_i and coo_j in-place
        # (e.g. moving diagonal-block columns first for MATMPIAIJ or
        # sorting unsorted rows). `rows` is newly allocated, so we must
        # also pass a copy of `a.indices` to avoid corrupting `a`.
        indices = a.indices.astype(petsc_int_dtype, copy=True)
        data = xp.ascontiguousarray(a.data)

        sizes = (n, n)
        if self._local_rows is not None:
            num_local_rows = self._local_rows[1] - self._local_rows[0]
            # NOTE: PETSc requires that the row and column distribution
            # is the same, especially since we want to get only a part
            # of the solution vector in the end. Since we feed in the
            # values along a range of rows, the setup here will probably
            # incur some communication.
            sizes = ((num_local_rows, n), (num_local_rows, n))
            # Include the rank offset.
            rows += self._local_rows[0]

        mat = petsc.Mat().create(comm=self._mpi_comm)
        mat.setSizes(sizes)
        mat.setType(self._sparse_mat_type)

        if self._mproperty is not None:
            mat.setOption(self._mproperty, True)
        if self._structurally_symmetric:
            mat.setOption(petsc.Mat.Option.STRUCTURALLY_SYMMETRIC, True)

        libpetsc.MatSetPreallocationCOO(
            mat.handle,
            a.data.size,
            _get_data_pointer(rows),
            _get_data_pointer(indices),
        )
        # TODO: Later one will just have to update the `data` buffer
        # in-place, and call MatSetValuesCOO again.
        libpetsc.MatSetValuesCOO(
            mat.handle,
            _get_data_pointer(data),
            petsc.InsertMode.INSERT_VALUES,
        )
        mat.assemble()
        return mat

    def _create_petsc_array(self, arr: NDArray) -> petsc.Mat:
        """Creates a dense PETSc matrix wrapping `arr`.

        Parameters
        ----------
        arr : NDArray
            The array to convert to a PETSc matrix.

        Returns
        -------
        petsc.Mat
            The dense PETSc matrix wrapping `arr`.

        """
        sizes = arr.shape
        if self._distributed:
            num_local_rows = self._local_rows[1] - self._local_rows[0]
            if sizes[0] != num_local_rows:
                raise ValueError(
                    f"Local array shape {sizes} does not match the "
                    f"expected local row count {num_local_rows}."
                )
            sizes = ((num_local_rows, petsc.DETERMINE), (petsc.DECIDE, sizes[1]))

        mat = petsc.Mat().create(comm=self._mpi_comm)
        mat.setSizes(sizes)
        mat.setType(self._dense_mat_type)

        if self._distributed:
            libpetsc.MatMPIDenseSetPreallocation(mat.handle, _get_data_pointer(arr))
        else:
            libpetsc.MatSeqDenseSetPreallocation(mat.handle, _get_data_pointer(arr))

        mat.assemble()
        return mat

    def _factorize(self, a: sparse.csr_matrix) -> None:
        """Assembles the PETSc matrix and runs KSP/PC factorization."""
        if not sparse.isspmatrix_csr(a):
            raise ValueError("Matrix a must be in CSR format.")

        petsc_int_dtype = xp.dtype(petsc.IntType)
        for name, arr in (("indptr", a.indptr), ("indices", a.indices)):
            if arr.dtype != petsc_int_dtype:
                if not xp.can_cast(arr.dtype, petsc_int_dtype, casting="safe"):
                    raise ValueError(
                        f"Data type of a.{name} ({arr.dtype}) cannot be safely "
                        f"cast to PETSc int type ({petsc_int_dtype})."
                    )
                if name not in self._warned_index_upcast and quatrex_comm.rank == 0:
                    self._warned_index_upcast.add(name)
                    warnings.warn(
                        f"Data type of a.{name} ({arr.dtype}) does not match "
                        f"PETSc int type ({petsc_int_dtype}); upcasting to "
                        f"{petsc_int_dtype}.",
                        UserWarning,
                    )

        with profiler.profile_range(
            label="PETSc: factorization", level="default", comm=self._comm
        ):
            self._reset()
            self._matrix = self._create_petsc_csr(a)
            self._ksp.setOperators(self._matrix)
            self._ksp.setUp()

    def _mat_solve(self, b: np.ndarray, x: np.ndarray) -> None:
        """Executes a single PETSc `KSP.matSolve` on Fortran-ordered
        host arrays."""
        rhs = solution = None
        try:
            rhs = self._create_petsc_array(b)
            solution = self._create_petsc_array(x)
            self._ksp.matSolve(rhs, solution)
        finally:
            if rhs is not None:
                rhs.destroy()
            if solution is not None:
                solution.destroy()

    def _solve(self, b: NDArray) -> NDArray:
        """Solves the factorized system for `b` using PETSc."""
        with profiler.profile_range(
            label="PETSc: solve", level="default", comm=self._comm
        ):
            b_shape = b.shape
            if b.ndim == 1:
                b = b[:, xp.newaxis]

            if not xp.isfortran(b):
                b = xp.asfortranarray(b)

            transferred = False
            if get_array_module_name(b) == "cupy":
                # NOTE: PETSc cannot handle CuPy arrays for the RHS and
                # the solution directly, so we need to transfer the data
                # to NumPy arrays.
                b = np.asfortranarray(b.get())
                transferred = True

            x = np.empty_like(b, order="F")
            nrhs = b.shape[1]

            if self._distributed and self._mat_solver_type == "superlu_dist":
                # Workaround for SuperLU_DIST caching nrhs-sized buffers
                # in SolveStruct across KSP.matSolve calls on the same
                # factors.
                if self._last_nrhs is None:
                    self._last_nrhs = nrhs
                if nrhs == self._last_nrhs:
                    self._mat_solve(b, x)
                else:
                    batch = self._last_nrhs
                    for start in range(0, nrhs, batch):
                        stop = min(start + batch, nrhs)
                        width = stop - start
                        if width == batch:
                            b_chunk = np.asfortranarray(b[:, start:stop])
                            x_chunk = np.empty_like(b_chunk, order="F")
                            self._mat_solve(b_chunk, x_chunk)
                            x[:, start:stop] = x_chunk
                        else:
                            b_pad = np.zeros(
                                (b.shape[0], batch), dtype=b.dtype, order="F"
                            )
                            b_pad[:, :width] = b[:, start:stop]
                            x_pad = np.empty_like(b_pad, order="F")
                            self._mat_solve(b_pad, x_pad)
                            x[:, start:stop] = x_pad[:, :width]
            else:
                self._mat_solve(b, x)

            if transferred:
                # NOTE: Transfer the solution back to the original CuPy
                # array.
                x = xp.asarray(x)

            return x.reshape(b_shape)
