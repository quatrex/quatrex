# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the hybrid FEAST-Beyn NEVP solver."""

import warnings

import numpy as np

from qttools import NDArray, xp
from qttools.kernels import linalg
from qttools.kernels.operator import operator_inverse
from qttools.nevp.nevp import NEVP


class FeastBeyn(NEVP):
    r"""Hybrid FEAST-Beyn contour integral method for solving NEVPs.[^1]

    The eigenpairs inside an annulus \(r_i < |\lambda| < r_o\) are
    first approximated with Beyn's method[^2] and then refined with
    FEAST-type residual iterations that reuse the operator inverses at
    the quadrature points. With the current eigenpair approximations
    \((\Lambda, X)\) and residual \(R = [T(\lambda_k) x_k]_k\), the
    moments of one iteration are

    \[
        Q_p = \frac{1}{2\pi i} \oint_\Gamma z^p
        \left( X - T(z)^{-1} R \right) (z I - \Lambda)^{-1} \, dz,
        \quad p = 0, 1,
    \]

    which are projected and solved exactly as in Beyn's method.

    The size of the search subspace is estimated from the number of
    eigenvalues inside the annulus, obtained with the argument
    principle:

    \[
        n_\Gamma = \frac{1}{2\pi i} \oint_\Gamma
        \mathrm{tr}\left( T(z)^{-1} T'(z) \right) \, dz.
    \]

    Eigenpairs whose eigenvalue jumps by more than `spurious_tol`
    (relative) away from every eigenvalue of the previous iteration
    without being converged are flagged as spurious. Spurious
    eigenpairs are not returned: their eigenvalues are set to zero,
    like the padding of the truncated subspace in
    [`Beyn`][qttools.nevp.Beyn].

    As in the paper, all columns are updated with the same iteration,
    also those with eigenvalues outside the annulus. These converge
    towards the eigenpairs closest to the contour, which accelerates the
    convergence inside the annulus, and they are returned as well.
    However, only the eigenpairs inside the annulus enter the
    convergence criterion. Columns with eigenvalues at zero, infinity,
    or non-finite eigenvalues are restarted with random vectors.

    [^1]: J. Brenneck and E. Polizzi, An Iterative Method for Contour-
    Based Nonlinear Eigensolvers, arXiv:2007.03000, 2020.

    [^2]: W.-J. Beyn, An integral method for solving nonlinear
    eigenvalue problems, Linear Algebra and its Applications, 2012.

    Parameters
    ----------
    r_o : float
        The outer radius of the annulus for the contour integration.
    r_i : float
        The inner radius of the annulus for the contour integration.
    num_quad_points : int
        The number of quadrature points per circle.
    m_0 : int, optional
        Size of the search subspace. If `None` (default), it is set to
        `subspace_factor` times the number of eigenvalues inside the
        annulus.
    subspace_factor : float, optional
        Factor between the subspace size and the number of eigenvalues
        inside the annulus. Only used if `m_0` is `None`.
    min_subspace : int, optional
        Lower bound for the estimated subspace size. Guards against an
        underestimated eigenvalue count (e.g. for a too thin annulus).
        Capped at the system dimension. Only used if `m_0` is `None`.
    max_iterations : int, optional
        Maximum number of FEAST iterations after the Beyn step.
    min_iterations : int, optional
        Minimum number of FEAST iterations after the Beyn step. The
        convergence check is skipped before that. Must not exceed
        `max_iterations`.
    tol : float, optional
        Tolerance on the relative residual
        \(\|T(\lambda)x\| / (\|x\| \sum_n \|a_n\|_F |\lambda|^n)\).
    spurious_tol : float, optional
        Relative distance an eigenvalue may have from all eigenvalues
        of the previous iteration before it is flagged as spurious.
    num_threads_contour : int, optional
        The number of cuda threads to use for the operator inverses.
        Only relevant for GPU computations.
    eig_compute_location : str, optional
        Where to solve the reduced eigenproblem. Can be "numpy",
        "cupy" or "nvmath".
    project_compute_location : str, optional
        Where to compute the SVD or QR of the projector. Can be either
        "numpy" or "cupy".
    use_qr : bool, optional
        Whether to use a QR instead of an SVD for the projection.
    use_pinned_memory : bool, optional
        Whether to use pinned memory if cupy is used.
    verbose : bool, optional
        Whether to print diagnostics for every FEAST iteration (subspace
        size, number of eigenvalues inside the annulus, converged,
        spurious and restarted columns, residuals and eigenvalue
        shifts). Statistics are taken over the whole batch. This forces
        device synchronizations and should only be used for debugging.

    """

    def __init__(
        self,
        r_o: float,
        r_i: float,
        num_quad_points: int,
        m_0: int | None = None,
        subspace_factor: float = 1.5,
        min_subspace: int = 20,
        max_iterations: int = 5,
        min_iterations: int = 0,
        tol: float = 1e-8,
        spurious_tol: float = 1e-2,
        num_threads_contour: int = 1024,
        eig_compute_location: str = "numpy",
        project_compute_location: str = "numpy",
        use_qr: bool = False,
        use_pinned_memory: bool = True,
        verbose: bool = False,
    ):
        """Initializes the FEAST-Beyn NEVP solver."""
        self.r_o = r_o
        self.r_i = r_i
        self.num_quad_points = num_quad_points
        self.m_0 = m_0
        self.subspace_factor = subspace_factor
        self.min_subspace = min_subspace
        self.max_iterations = max_iterations
        if not 0 <= min_iterations <= max_iterations:
            raise ValueError(
                f"min_iterations ({min_iterations}) must be between 0 and "
                f"max_iterations ({max_iterations})."
            )
        self.min_iterations = min_iterations
        self.tol = tol
        self.spurious_tol = spurious_tol
        self.num_threads_contour = num_threads_contour
        self.eig_compute_location = eig_compute_location
        self.project_compute_location = project_compute_location
        self.use_qr = use_qr
        self.use_pinned_memory = use_pinned_memory
        self.verbose = verbose

        self.rng = xp.random.default_rng(42)

    # Relative distance to zero / infinity below which an eigenvalue is
    # considered degenerate and its column is restarted.
    _degenerate_ratio = 1e-8

    def _compute_inverses(
        self, a_xx: tuple[NDArray, ...]
    ) -> tuple[NDArray, NDArray, NDArray]:
        r"""Computes the operator inverses at all nodes of both circles.

        The inverses are kept in memory for all FEAST iterations, so
        there is no batching over the quadrature points.

        The trapezoidal rule on a circle has the uniform weight `1 / n`.
        Together with \(dz = i z \, d\theta\), the contour integral
        \(\frac{1}{2\pi i}\oint f(z) \, dz\) becomes
        \(\sum_j w_j z_j f(z_j)\). The annulus is the outer circle
        minus the inner one, hence the weights are `1 / n` on the outer
        and `-1 / n` on the inner circle.

        Returns
        -------
        z : NDArray
            The nodes of the outer, then the inner circle, with shape
            `(1, 2n, 1, 1)`.
        w : NDArray
            The signed weights, with shape `(1, 2n, 1, 1)`.
        inv : NDArray
            The operator inverses, with shape `(batch, 2n, d, d)`.

        """
        in_type = a_xx[0].dtype
        n = self.num_quad_points
        # Same nodes as in Beyn.
        phase = xp.exp(2j * xp.pi * (xp.arange(n) + 1.5) / n)
        z = xp.concatenate((self.r_o * phase, self.r_i * phase)).reshape(1, -1, 1, 1)
        w = xp.concatenate((xp.full(n, 1 / n), xp.full(n, -1 / n))).reshape(1, -1, 1, 1)

        a_xx_b = [a_x[:, xp.newaxis, :, :] for a_x in a_xx]
        inv = operator_inverse(a_xx_b, z, in_type, in_type, self.num_threads_contour)

        return z, w, inv

    def _count_eigenvalues(
        self,
        a_xx: tuple[NDArray, ...],
        contour: tuple[NDArray, NDArray, NDArray],
    ) -> NDArray:
        """Counts the eigenvalues inside the annulus (argument principle).

        Returns
        -------
        counts : NDArray
            The number of eigenvalues inside the annulus per batch.

        """
        z, w, inv = contour
        b = len(a_xx) // 2
        d_operator = sum(
            n * z ** (n - 1) * a_xn[:, xp.newaxis, :, :]
            for a_xn, n in zip(a_xx, range(-b, b + 1))
            if n != 0
        )
        # tr(A @ B) without forming the product.
        trace = xp.einsum("bqij,bqji->bq", inv, d_operator)
        counts = xp.real(xp.sum((w * z)[..., 0, 0] * trace, axis=1))

        return xp.rint(counts).astype(int)

    def _moments(
        self,
        contour: tuple[NDArray, NDArray, NDArray],
        x: NDArray,
        residual: NDArray,
        ws: NDArray,
        probe: NDArray,
    ) -> tuple[NDArray, NDArray]:
        """Computes the zeroth and first moment of the hybrid iteration.

        Columns flagged in `probe` are treated as plain Beyn probing
        vectors, i.e. their moments are those of `T(z)^{-1} x`.

        """
        z, w, inv = contour
        rhs = xp.where(probe[:, xp.newaxis, :], x, residual)[:, xp.newaxis]
        ws_b = xp.where(probe, 0, ws)[:, xp.newaxis, xp.newaxis, :]
        probe_b = probe[:, xp.newaxis, xp.newaxis, :]

        g = inv @ rhs
        term = w * z * xp.where(probe_b, g, (x[:, xp.newaxis] - g) / (z - ws_b))

        return xp.sum(term, axis=1), xp.sum(z * term, axis=1)

    def _project_and_solve(self, q0: NDArray, q1: NDArray) -> tuple[NDArray, NDArray]:
        """Projects onto the linear subspace and solves the reduced EVP.

        For the SVD, truncated singular values are handled by zeroing
        the corresponding rows and columns of the reduced matrix, which
        yields zero eigenvalues (outside the annulus) for them.

        """
        if self.use_qr:
            q, r = linalg.qr(
                q0,
                compute_module=self.project_compute_location,
                use_pinned_memory=self.use_pinned_memory,
            )
            a = q.conj().swapaxes(-2, -1) @ q1 @ linalg.inv(r)
            basis = q
        else:
            d = q0.shape[-2]
            u, s, vh = linalg.svd(
                q0,
                full_matrices=False,
                compute_module=self.project_compute_location,
                use_pinned_memory=self.use_pinned_memory,
            )
            eps_svd = s.max(axis=-1, keepdims=True) * d * xp.finfo(q0.dtype).eps
            keep = s > eps_svd
            s_inv = xp.where(keep, 1 / xp.where(keep, s, 1), 0)
            a = u.conj().swapaxes(-2, -1) @ q1 @ vh.conj().swapaxes(-2, -1)
            a = keep[..., :, xp.newaxis] * a * s_inv[..., xp.newaxis, :]
            basis = u

        ws, v = linalg.eig(
            a,
            compute_module=self.eig_compute_location,
            use_pinned_memory=self.use_pinned_memory,
        )
        return ws, basis @ v

    @staticmethod
    def _apply_operator(a_xx: tuple[NDArray, ...], ws: NDArray, vs: NDArray) -> NDArray:
        """Computes the residual block `[T(w_k) v_k]_k`."""
        b = len(a_xx) // 2
        residual = xp.zeros_like(vs)
        for a_xn, n in zip(a_xx, range(-b, b + 1)):
            residual += a_xn @ (vs * ws[:, xp.newaxis, :] ** n)
        return residual

    @staticmethod
    def _relative_residuals(
        a_xx: tuple[NDArray, ...], ws: NDArray, vs: NDArray, residual: NDArray
    ) -> NDArray:
        """Computes the relative residuals of the eigenpairs."""
        b = len(a_xx) // 2
        scale = sum(
            xp.linalg.norm(a_xn, axis=(-2, -1))[:, xp.newaxis] * xp.abs(ws) ** n
            for a_xn, n in zip(a_xx, range(-b, b + 1))
        )
        return xp.linalg.norm(residual, axis=-2) / (xp.linalg.norm(vs, axis=-2) * scale)

    def _inside(self, ws: NDArray) -> NDArray:
        """Returns a mask of finite eigenvalues inside the annulus."""
        abs_ws = xp.abs(ws)
        return xp.isfinite(ws) & (abs_ws > self.r_i) & (abs_ws < self.r_o)

    def _degenerate(self, ws: NDArray) -> NDArray:
        """Returns a mask of eigenvalues that cannot be iterated.

        These are non-finite eigenvalues and eigenvalues at (numerically)
        zero or infinity, where the Laurent polynomial cannot be
        evaluated. Zero eigenvalues also stem from the truncated
        singular values in the projection.

        """
        abs_ws = xp.abs(ws)
        return (
            ~xp.isfinite(ws)
            | (abs_ws < self._degenerate_ratio * self.r_i)
            | (abs_ws > self.r_o / self._degenerate_ratio)
        )

    def _flag_spurious(
        self,
        ws: NDArray,
        ws_prev: NDArray,
        residuals: NDArray,
    ) -> NDArray:
        """Flags unconverged eigenvalues that are far from all previous ones.

        All non-degenerate eigenvalues of the previous iteration serve as
        references, also those outside the annulus, so that eigenvalues
        crossing the contour are not flagged. Degenerate ones are set to
        infinity to exclude them from the minimum distance.

        """
        ws_prev = xp.where(self._degenerate(ws_prev), xp.inf, ws_prev)
        distance = xp.min(
            xp.abs(ws[:, :, xp.newaxis] - ws_prev[:, xp.newaxis, :]), axis=-1
        ) / xp.maximum(xp.abs(ws), 1)
        return (distance > self.spurious_tol) & ~(residuals < self.tol)

    def _random(self, shape: tuple[int, ...], dtype: xp.dtype) -> NDArray:
        """Returns random complex probing vectors."""
        return (self.rng.random(shape) + 1j * self.rng.random(shape)).astype(dtype)

    def _subspace_size(
        self,
        a_xx: tuple[NDArray, ...],
        contour: tuple[NDArray, NDArray, NDArray],
    ) -> int:
        """Determines the size of the search subspace."""
        d = a_xx[0].shape[-1]
        if self.m_0 is not None:
            m = self.m_0
        else:
            counts = self._count_eigenvalues(a_xx, contour)
            num_eigs = int(counts.max())
            m_est = int(np.ceil(self.subspace_factor * num_eigs))
            # The floor alone must not trigger the warning below.
            m = max(m_est, min(self.min_subspace, d))
            if self.verbose:
                self._print(
                    f"argument-principle count per batch: min {int(counts.min())}, "
                    f"max {num_eigs} -> estimate {m_est}, "
                    f"min_subspace {self.min_subspace} -> m = {m}"
                )

        if m > d:
            warnings.warn(
                f"Subspace size {m} is larger than the dimension of the "
                f"system {d}. Setting subspace size to {d}.",
                RuntimeWarning,
            )
            m = d

        return max(m, 1)

    @staticmethod
    def _print(msg: str) -> None:
        """Prints a debug message."""
        print(f"[FEAST-Beyn] {msg}", flush=True)

    def _log_iteration(
        self,
        iteration: int,
        ws: NDArray,
        ws_prev: NDArray | None,
        inside: NDArray,
        spurious: NDArray,
        degenerate: NDArray,
        residuals: NDArray,
    ) -> None:
        """Prints the diagnostics of one iteration (batch aggregated)."""
        relevant = inside & ~spurious
        converged = relevant & (residuals < self.tol)
        res_relevant = xp.where(relevant, residuals, 0)
        res_inside = xp.where(inside, residuals, xp.nan)

        n_rel = int(xp.sum(relevant))
        max_res = float(xp.max(res_relevant)) if n_rel else float("nan")
        med_res = (
            float(xp.nanmedian(res_inside)) if int(xp.sum(inside)) else float("nan")
        )

        if ws_prev is not None:
            # Shift of each relevant eigenvalue to the closest previous one.
            prev = xp.where(self._degenerate(ws_prev), xp.inf, ws_prev)
            shift = xp.min(
                xp.abs(ws[:, :, xp.newaxis] - prev[:, xp.newaxis, :]), axis=-1
            ) / xp.maximum(xp.abs(ws), 1)
            shift = xp.where(relevant, shift, 0)
            shift_str = f"{float(xp.max(shift)):.2e}" if n_rel else "nan"
        else:
            shift_str = "-"

        step = "Beyn" if iteration == 0 else f"it {iteration:2d}"
        self._print(
            f"{step}: m={ws.shape[-1]} | inside {int(xp.sum(inside))} | "
            f"relevant {n_rel} | converged {int(xp.sum(converged))}/{n_rel} | "
            f"spurious {int(xp.sum(spurious))} | restarted {int(xp.sum(degenerate))} | "
            f"outside {int(xp.sum(~inside & ~degenerate))} | "
            f"max res (relevant) {max_res:.2e} | median res (inside) {med_res:.2e} | "
            f"max rel. shift {shift_str}"
        )

    def _solve(self, a_xx: tuple[NDArray, ...]) -> tuple[NDArray, NDArray]:
        """Solves the batched NEVP with the hybrid iteration."""
        in_type = a_xx[0].dtype
        batchsize = a_xx[0].shape[0]
        d = a_xx[0].shape[-1]

        contour = self._compute_inverses(a_xx)
        m = self._subspace_size(a_xx, contour)

        # Beyn step: all columns are probing vectors.
        x = self._random((batchsize, d, m), in_type)
        probe = xp.ones((batchsize, m), dtype=bool)
        q0, q1 = self._moments(contour, x, x, xp.zeros((batchsize, m)), probe)
        ws, vs = self._project_and_solve(q0, q1)

        spurious = xp.zeros((batchsize, m), dtype=bool)
        ws_prev = None
        converged = False
        for iteration in range(self.max_iterations + 1):
            vs = vs / xp.linalg.norm(vs, axis=-2, keepdims=True)
            inside = self._inside(ws)
            probe = self._degenerate(ws)
            ws_safe = xp.where(probe, 1, ws)
            residual = self._apply_operator(a_xx, ws_safe, vs)
            residuals = self._relative_residuals(a_xx, ws_safe, vs, residual)

            if ws_prev is not None:
                spurious = inside & self._flag_spurious(ws, ws_prev, residuals)

            if self.verbose:
                self._log_iteration(
                    iteration, ws, ws_prev, inside, spurious, probe, residuals
                )

            relevant = inside & ~spurious
            if iteration >= self.min_iterations and xp.all(
                ~relevant | (residuals < self.tol)
            ):
                converged = True
                break

            if iteration == self.max_iterations:
                break

            # All columns are updated with the hybrid iteration, as in
            # Alg. 3 of the paper. Only degenerate columns are restarted.
            vs = xp.where(
                probe[:, xp.newaxis, :], self._random((batchsize, d, m), in_type), vs
            )
            q0, q1 = self._moments(contour, vs, residual, ws_safe, probe)
            ws_prev = ws
            ws, vs = self._project_and_solve(q0, q1)

        if self.verbose:
            self._print(
                f"{'converged' if converged else 'NOT converged'} after "
                f"{iteration} FEAST iteration(s); returning {int(xp.sum(spurious))} "
                f"spurious eigenvalue(s) as zero"
            )

        if not converged:
            warnings.warn(
                f"FEAST-Beyn did not converge in {self.max_iterations} "
                f"iterations (max relative residual "
                f"{float(xp.max(xp.where(relevant, residuals, 0))):.2e}).",
                RuntimeWarning,
            )

        # Eigenpairs outside the annulus are kept (as in Beyn), since
        # the downstream mode selection filters them by residual.
        ws = xp.where(spurious | ~xp.isfinite(ws), 0, ws).astype(in_type)
        return ws, vs.astype(in_type)

    def __call__(self, a_xx: tuple[NDArray, ...]) -> tuple[NDArray, NDArray]:
        """Solves the polynomial eigenvalue problem through contour integration.

        Parameters
        ----------
        a_xx : tuple[NDArray, ...]
            The coefficient blocks of the non-linear eigenvalue problem
            from lowest to highest order.

        Returns
        -------
        ws : NDArray
            The eigenvalues. Spurious eigenvalues are set to zero.
        vs : NDArray
            The right eigenvectors.

        """
        if a_xx[0].ndim == 2:
            a_xx = tuple(a_x[xp.newaxis, :, :] for a_x in a_xx)

        batch_shape = a_xx[0].shape[:-2]
        d = a_xx[0].shape[-1]
        a_xx = tuple(a_x.reshape(-1, d, d) for a_x in a_xx)

        ws, vs = self._solve(a_xx)
        m = ws.shape[-1]
        return ws.reshape(*batch_shape, m), vs.reshape(*batch_shape, d, m)
