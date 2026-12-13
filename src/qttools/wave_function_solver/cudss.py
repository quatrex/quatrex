# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the cuDSS wave function solver."""

try:
    import ctypes

    import cupy as cp
    import nvmath
    from nvmath.bindings import cudss

    cudss_matrix_properties = {
        "symmetric_positive_definite": cudss.MatrixType.SPD,
        "symmetric_indefinite": cudss.MatrixType.SYMMETRIC,
        "hermitian_positive_definite": cudss.MatrixType.HPD,
        "hermitian_indefinite": cudss.MatrixType.HERMITIAN,
        "general": cudss.MatrixType.GENERAL,
    }

    cudss_matrix_views = {
        "full": cudss.MatrixViewType.FULL,
        "upper": cudss.MatrixViewType.UPPER,
        "lower": cudss.MatrixViewType.LOWER,
    }

    cudss_value_types = {
        cp.dtype("float32"): nvmath.CudaDataType.CUDA_R_32F,
        cp.dtype("float64"): nvmath.CudaDataType.CUDA_R_64F,
        cp.dtype("complex64"): nvmath.CudaDataType.CUDA_C_32F,
        cp.dtype("complex128"): nvmath.CudaDataType.CUDA_C_64F,
    }

    NAME_LEN = 64

    ALLOC = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_void_p,
    )
    FREE = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
    )

    class DeviceMemHandler(ctypes.Structure):
        _fields_ = [
            ("ctx", ctypes.c_void_p),
            ("device_alloc", ALLOC),
            ("device_free", FREE),
            ("name", ctypes.c_char * NAME_LEN),
        ]

    _live = {}

    def _alloc(ctx, ptr_out, size, stream):
        try:
            with cp.cuda.ExternalStream(stream or 0):
                mem = cp.cuda.alloc(size)
            _live[mem.ptr] = mem
            ptr_out[0] = mem.ptr
            return 0
        except Exception:
            return 1

    def _free(ctx, ptr, size, stream):
        _live.pop(ptr, None)
        return 0

    # If the callbacks are garbage collected, cuDSS will crash.
    _alloc_cb, _free_cb = ALLOC(_alloc), FREE(_free)
    _handler = DeviceMemHandler(None, _alloc_cb, _free_cb, b"cupy_pool")
    cudss_available = True


except ImportError:
    cudss_available = False

import os

import numpy as np
from mpi4py import MPI

from qttools import NDArray, sparse, xp
from qttools.comm import comm as quatrex_comm
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.profiling.profiler import QTX_PROFILE_LEVEL
from qttools.utils.gpu_utils import get_array_module_name, synchronize_current_stream
from qttools.wave_function_solver.solver import (
    MATRIX_DTYPES,
    MATRIX_PROPERTIES,
    SolverState,
    WFSolver,
)

profiler = Profiler()


class cuDSS(WFSolver):
    """Wavefunction solver using NVIDIA's cuDSS library for sparse
    direct solves on GPUs.

    For distributed solves, the user must provide a communicator and the
    local row distribution. The communicator must be compatible with the
    cuDSS communication layer, which can be set via the `CUDSS_COMM_LIB`
    environment variable. The local row distribution is specified as a
    tuple of the form `(start_row, end_row)` for each process.

    Note that even though cuDSS MGMN mode takes `end_row` to be
    inclusive, we use the exclusive convention in this solver to be
    consistent with Python slicing.

    The solver also supports multithreading via the cuDSS threading
    layer, which can be set via the `CUDSS_THREADING_LIB` environment
    variable.

    To reuse symbolic analysis across multiple `factorize` calls, the
    `indptr` and `indices` device buffers of the CSR matrix must remain
    at the same memory addresses as when `analyze` was called (only
    `a.data` values may change).

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        `xp.dtype("complex128")`.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is `"general"`.
    matrix_view : str, optional
        Sparsity view of the system matrix (`"full"`, `"upper"`, or
        `"lower"`). Default is `"full"`.
    comm : _SubCommunicator, optional
        The communicator for distributed solves. Must be provided
        together with `local_rows`.
    local_rows : tuple[int, int], optional
        Exclusive `(start_row, end_row)` range owned by this rank for
        distributed solves. Must be provided together with `comm`.

    """

    supports_analysis: bool = True
    supports_factorization: bool = True
    supports_distributed: bool = True
    preferred_format: str = "csr"
    valid_dtypes: tuple[xp.dtype, ...] = MATRIX_DTYPES
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full", "upper", "lower")

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
    ) -> None:
        """Initializes the cuDSS solver."""
        if not cudss_available:
            raise ImportError(
                "nvmath or its cudss bindings are not available. "
                "Please install them to use this solver."
            )

        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        self._mproperty = cudss_matrix_properties[self.matrix_property]
        self._mview = cudss_matrix_views[self.matrix_view]
        self._value_type = cudss_value_types[self.matrix_dtype]

        self._solver_handle = cudss.create()
        # Set the cudss memory handler to use CuPy's memory pool for
        # device allocations.
        cudss.set_device_mem_handler(self._solver_handle, ctypes.addressof(_handler))

        self._solver_config = cudss.config_create()
        self._solver_data = cudss.data_create(self._solver_handle)

        self._matrix_handle = None
        self._indptr_ptr = None
        self._indices_ptr = None
        self._nrows_global = None
        # Keep Python references to the GPU buffers backing
        # _matrix_handle so CuPy's memory pool cannot reclaim them
        # between phases.
        self._indptr = None
        self._indices = None
        self._data = None

        self._cudss_local_rows = None
        if local_rows is not None:
            start, stop = local_rows
            # NOTE: cuDSS uses inclusive end row.
            self._cudss_local_rows = (int(start), int(stop) - 1)

        if comm is not None:
            comm_lib = os.getenv("CUDSS_COMM_LIB")

            if comm_lib is None:
                raise ValueError(
                    "CUDSS_COMM_LIB environment variable is not set. "
                    "Please set it to the path to your "
                    "'libcudss_commlayer_<mpi|nccl>.so' shared library."
                )

            # Set up communication layer.
            cudss.set_comm_layer(self._solver_handle, comm_lib)

            # Keep the communicator alive to avoid garbage collection of
            # the underlying MPI communicator.
            self._mpi_comm = comm._mpi_comm
            host_comm_address = MPI._addressof(comm._mpi_comm)
            host_comm_size = MPI._sizeof(MPI.Comm)
            cudss.data_set(
                self._solver_handle,
                self._solver_data,
                cudss.DataParam.COMM_HOST,
                host_comm_address,
                size_in_bytes=host_comm_size,
            )

            if "openmpi" in comm_lib.lower() or "mpich" in comm_lib.lower():
                device_comm_address = host_comm_address
                device_comm_size = host_comm_size

            elif "nccl" in comm_lib.lower():
                if not hasattr(comm, "_nccl_comm"):
                    raise ValueError(
                        "The provided communicator does not have an NCCL communicator. "
                        "Please set the backend to NCCL."
                    )
                # Keep this pointer alive to avoid garbage collection of
                # the underlying NCCL communicator.
                self._nccl_comm = ctypes.c_void_p(comm._nccl_comm._comm.comm)
                device_comm_address = ctypes.addressof(self._nccl_comm)
                device_comm_size = ctypes.sizeof(self._nccl_comm)
            else:
                raise ValueError(
                    f"Unsupported communication library '{comm_lib}'. "
                    "Please use a library that contains 'openmpi', 'mpich', or 'nccl' in its name."
                )

            cudss.data_set(
                self._solver_handle,
                self._solver_data,
                cudss.DataParam.COMM_DEVICE,
                device_comm_address,
                size_in_bytes=device_comm_size,
            )

        threading_lib = os.getenv("CUDSS_THREADING_LIB")
        if threading_lib is not None:
            cudss.set_threading_layer(self._solver_handle, threading_lib)

    def _reset(self) -> None:
        """Destroys the cached cuDSS matrix descriptor and buffer
        refs."""
        if getattr(self, "_matrix_handle", None) is not None:
            cudss.matrix_destroy(self._matrix_handle)
            self._matrix_handle = None
        self._indptr_ptr = None
        self._indices_ptr = None
        self._nrows_global = None
        self._indptr = None
        self._indices = None
        self._data = None

    def close(self) -> None:
        """Frees all cuDSS solver handles and internal data
        structures."""
        self._reset()
        if hasattr(self, "_solver_data") and self._solver_data is not None:
            cudss.data_destroy(self._solver_handle, self._solver_data)
            self._solver_data = None
        if hasattr(self, "_solver_config") and self._solver_config is not None:
            cudss.config_destroy(self._solver_config)
            self._solver_config = None
        if hasattr(self, "_solver_handle") and self._solver_handle is not None:
            cudss.destroy(self._solver_handle)
            self._solver_handle = None
        self._state = SolverState.UNINITIALIZED

    def __del__(self) -> None:
        self.close()

    def _validate_csr(self, a: sparse.spmatrix) -> None:
        """Validates that `a` is a CuPy CSR matrix indices."""
        if get_array_module_name(a) != "cupyx":
            raise ValueError(
                "System matrix a must be a CuPy sparse CSR matrix on the GPU. "
                "Please transfer it to the GPU before calling this method."
            )
        if not sparse.isspmatrix_csr(a):
            raise ValueError(f"cuDSS requires a CSR matrix, got {type(a).__name__}.")
        # Check that the matrix type matches the solver's matrix_dtype
        if a.dtype != self.matrix_dtype:
            raise ValueError(
                f"cuDSS requires a matrix of dtype {self.matrix_dtype}, got {a.dtype}."
            )

    def _create_cudss_csr(self, a: sparse.csr_matrix) -> int:
        """Creates a new cuDSS CSR descriptor for `a`.

        Parameters
        ----------
        a : sparse.csr_matrix
            The sparse system matrix in CSR format.

        Returns
        -------
        csr_handle : int
            The cuDSS matrix handle for the matrix `a`.

        """
        # NOTE: We assume that the matrix is always square and in the
        # case of a distributed matrix, we partition the matrix along
        # the rows.
        nrows = ncols = a.shape[1]

        nnz = a.nnz
        # TODO: Official documentation says nnz should be global.
        # if self._comm is not None:
        #     nnz = self._comm._mpi_comm.allreduce(nnz)

        if a.indptr.dtype == cp.int32:
            _index_dtype = nvmath.CudaDataType.CUDA_R_32I
        elif a.indptr.dtype == cp.int64:
            _index_dtype = nvmath.CudaDataType.CUDA_R_64I
        else:
            raise ValueError(
                f"cuDSS requires CSR matrix indices to be int32 or int64, got {a.indptr.dtype}."
            )

        csr_handle = cudss.matrix_create_csr(
            nrows=nrows,
            ncols=ncols,
            nnz=nnz,
            row_start=a.indptr.data.ptr,
            row_end=0,
            col_indices=a.indices.data.ptr,
            values=a.data.data.ptr,
            offset_type=_index_dtype,
            index_type=_index_dtype,
            value_type=self._value_type,
            mtype=self._mproperty,
            mview=self._mview,
            index_base=cudss.IndexBase.ZERO,
        )

        if self._cudss_local_rows is not None:
            cudss.matrix_set_distribution_row1d(csr_handle, *self._cudss_local_rows)

        return csr_handle

    def _create_cudss_array(self, arr: NDArray, nrows_global: int) -> int:
        """Creates a cuDSS wrapper for a column-major dense array.

        Used for the right-hand side and solution.

        Parameters
        ----------
        arr : NDArray
            The dense array for which to create the cuDSS wrapper.
        nrows_global : int
            The global number of rows of the array, which is required
            for distributed solves. If `arr` is a local slice of a
            distributed array, this should be the total number of rows
            in the global array.

        Returns
        -------
        array_handle : int
            The cuDSS matrix handle for the array `arr`.

        """
        array_handle = cudss.matrix_create_dn(
            nrows=nrows_global,  # global number of rows
            ncols=arr.shape[1],  # global number of columns
            ld=arr.shape[0],  # local (!) leading dimension
            values=arr.data.ptr,
            value_type=self._value_type,
            layout=cudss.Layout.COL_MAJOR,  # Fortran order
        )

        if self._cudss_local_rows is not None:
            cudss.matrix_set_distribution_row1d(array_handle, *self._cudss_local_rows)

        return array_handle

    def _execute_phase(
        self, phase: "cudss.Phase", matrix: int, solution: int, rhs: int
    ) -> None:
        """Executes a specific phase of the cuDSS solver.

        Parameters
        ----------
        phase : cudss.Phase
            The phase of the solver to execute (`ANALYSIS`,
            `FACTORIZATION`, `SOLVE`).
        matrix : int
            The cuDSS handle for the system matrix.
        solution : int
            The cuDSS handle for the solution array.
        rhs : int
            The cuDSS handle for the right-hand side array.

        """
        synchronize_current_stream()
        cudss.execute(
            handle=self._solver_handle,
            phase=phase,
            solver_config=self._solver_config,
            solver_data=self._solver_data,
            input_matrix=matrix,
            solution=solution,
            rhs=rhs,
        )
        synchronize_current_stream()

    def _analyze(self, a: sparse.csr_matrix) -> None:
        """Performs symbolic factorization of the CSR matrix `a`.

        Parameters
        ----------
        a : sparse.csr_matrix
            The sparse system matrix in CSR format.

        """

        # NOTE: We want to profile inside the method to be able to set
        # the communicator.
        with profiler.profile_range(
            label="cuDSS: analysis", level="default", comm=self._comm
        ):
            self._validate_csr(a)

            self._reset()
            self._matrix_handle = self._create_cudss_csr(a)
            self._indptr_ptr = a.indptr.data.ptr
            self._indices_ptr = a.indices.data.ptr
            self._nrows_global = a.shape[1]
            self._indptr = a.indptr
            self._indices = a.indices
            self._data = a.data

            self._execute_phase(cudss.Phase.ANALYSIS, self._matrix_handle, 0, 0)

            if QTX_PROFILE_LEVEL == "debug":
                mem_estimates = np.zeros(16, dtype=np.int64)
                size_written = np.zeros(1, dtype=np.uint64)
                cudss.data_get(
                    self._solver_handle,
                    self._solver_data,
                    cudss.DataParam.MEMORY_ESTIMATES,
                    mem_estimates.ctypes.data,
                    mem_estimates.nbytes,
                    size_written.ctypes.data,
                )
                message = (
                    f"\n[Memory, rank {quatrex_comm.rank}]: cudss memory estimates"
                )
                message += "\n" + "-" * 80
                message += f"\nPermanent Device Memory: {mem_estimates[0] / 1e9} GB"
                message += f"\nPeak Device Memory: {mem_estimates[1] / 1e9} GB"
                message += f"\nPermanent Host Memory: {mem_estimates[2] / 1e9} GB"
                message += f"\nPeak Host Memory: {mem_estimates[3] / 1e9} GB"
                message += "\n" + "-" * 80 + "\n"
                print(message, flush=True)

    def _factorize(self, a: sparse.csr_matrix) -> None:
        """Performs numerical factorization of the CSR matrix `a`.

        Parameters
        ----------
        a : sparse.csr_matrix
            The sparse system matrix in CSR format.

        """
        self._validate_csr(a)

        # It seems for reuse of analysis only indices need to stay at
        # the same memory location. The data can be updated.
        if a.indptr.data.ptr != self._indptr_ptr:
            raise ValueError(
                "Cannot reuse cuDSS analysis with a different matrix row pointer "
                "(indptr). Keep indptr/indices constant and update 'a.data' "
                "in-place, or call analyze(a) again."
            )
        if a.indices.data.ptr != self._indices_ptr:
            raise ValueError(
                "Cannot reuse cuDSS analysis with a different matrix column "
                "indices pointer (indices). Keep indptr/indices constant and "
                "update 'a.data' in-place, or call analyze(a) again."
            )

        with profiler.profile_range(
            label="cuDSS: factorization", level="default", comm=self._comm
        ):
            cudss.matrix_set_values(self._matrix_handle, a.data.data.ptr)
            self._data = a.data
            self._execute_phase(cudss.Phase.FACTORIZATION, self._matrix_handle, 0, 0)

    def _solve(self, b: NDArray) -> NDArray:
        """Solves the factorized linear system for `b`.

        Parameters
        ----------
        b : NDArray
            The dense right-hand side array on the GPU with shape
            `(n,)` or `(n, batchsize)`.

        Returns
        -------
        x : NDArray
            The solution array with the same shape as `b`.

        """
        if get_array_module_name(b) != "cupy":
            raise ValueError(
                "Right-hand side b must be a CuPy array on the GPU. "
                "Please transfer it to the GPU before calling this method."
            )
        if b.dtype != self.matrix_dtype:
            raise ValueError(
                f"cuDSS requires a right-hand side of dtype {self.matrix_dtype}, got {b.dtype}."
            )

        with profiler.profile_range(
            label="cuDSS: solve", level="default", comm=self._comm
        ):
            b_shape = b.shape
            if b.ndim == 1:
                b = b.reshape(-1, 1)

            # b needs to be fortran contiguous for cuDSS
            b = cp.asfortranarray(b)
            x = cp.zeros_like(b, order="F")

            # Dense descriptors are cheap and their column count changes,
            # so they are recreated on every call.
            solution_handle = rhs_handle = None
            try:
                solution_handle = self._create_cudss_array(
                    x, nrows_global=self._nrows_global
                )
                rhs_handle = self._create_cudss_array(
                    b, nrows_global=self._nrows_global
                )
                self._execute_phase(
                    cudss.Phase.SOLVE, self._matrix_handle, solution_handle, rhs_handle
                )
            finally:
                for handle in (solution_handle, rhs_handle):
                    if handle is not None:
                        cudss.matrix_destroy(handle)

            return x.reshape(b_shape)
