# Polynomial Eigenvalue Problem Solver

When using the `spectral` methods for the open boundary conditions, a
polynomial eigenvalue problem needs to be solved. The polynomial
eigenvalue problem is defined as:

$$
\begin{equation}
\sum \limits_{n=-1}^{+1} \lambda^{n} \mathbf{m}_{n} \mathbf{v} = 0
\label{eq:poly_eig}
\end{equation}
$$

!!! info "Eigenvalue Problem Solver"
    The method for the polynomial eigenvalue problem can be set through
    the parameter [`nevp_solver`](../parameters/obc.md#nevp_solver).

## Periodicity

Additional periodicity properties of the contact can used to reduce the
complexity of the problem. Periodicity in transport direction leads to a
smaller polynomial eigenvalue problem with a higher degree as in

$$
\begin{equation}
\sum \limits_{n=-b}^{+b} \hat{\lambda}^{n} \hat{\mathbf{m}}_{n}
\hat{\mathbf{v}} = 0,
\label{eq:poly_eig_transport}
\end{equation}
$$

where $b$ corresponds to the number of periodic repetitions in transport
direction and $\hat{\mathbf{m}}$ are subblocks of the system matrix that
correspond to a smaller unit cell.

The full eigenvectors can be
reconstructed from
$\hat{\mathbf{v}}$ as

$$
\begin{equation}
\mathbf{v} = \begin{bmatrix}
\hat{\mathbf{v}} \\
\lambda \hat{\mathbf{v}} \\
\lambda^{2} \hat{\mathbf{v}} \\
\vdots
\end{bmatrix}
\label{eq:poly_eig_multi}
\end{equation}
$$

while the eigenvalues can be obtained from $\lambda =
\hat{\lambda}^{b}$.

Potentially, periodicity in non-transport directions can also be
exploited to further reduce the problem size. This would lead to
multiple, but smaller problems with the same degree. This is currently a
feature in development and will be further ellaborated on after full
integration.

## Linearization

Linearization of the polynomial eigenvalue problem is the simplest
solution method. There are many ways to linearize the problem, but we
currently implement the method described in [^1]. This has one advantage
that the resulting system is normal (i.e. it has the form
$\mathbf{A}\vec{x} = \lambda \vec{x}$). After linearization, the problem
can be solved using the standard LAPACK `geev` routine.

!!! info "Optimizing the performance of the eigenvalue solver"
    NVIDIA has an optimized routine for solving general eigenvalue
    problems. To use this routine, the
    [`eig_compute_location`](../parameters/nevp.md#eig_compute_location)
    parameter should be set to `"cupy"`. Note that this option will be
    refactored and in the future, the best option will be determined
    automatically.

[^1]: Brück, Sascha. Ab-initio quantum transport simulations for
    nanoelectronic devices. Diss. ETH Zurich, 2017.

## Contour Integral Methods

Instead of linearization, contour integral methods can be used to solve
the polynomial eigenvalue problem. The idea is to use a contour integral
to project the system onto a subspace and then solve a smaller
eigenvalue problem. These methods can be more efficient, but require
more complex implementation and careful parameter tuning. While many
different contour integral methods exist, we currently support Beyn's
method and a hybrid FEAST-Beyn method.

<!-- NOTE: Included as snippet for dynamic coloring -->
--8<-- "docs/assets/images/nevp/contour.svg"

/// figure-caption | #contour
Annular contour used in the contour integral method.
///

As mentioned in [`obc`](obc.md) only the reflected modes contribute to
the surface Green's function $\mathbf{g}^R$. In particular, reflected
modes are characterized by eigenvalues with $|\lambda| \geq 1$.
Furthermore, reflected modes with high $|\lambda|$ values are not
strongly contributing to $\mathbf{g}^R$. Thus, by plotting the
eigenvalues on a complex plane (see [Figure 1](#contour)), an annulus
around the origin can be identified and it is sufficient to capture all
relevant eigenvalues.

The annulus should be chosen with an inner radius slightly smaller than
one and a "large" outer radius. Choosing the outer radius too large can
lead to the contour method not converging, while choosing it too small
can lead to missing relevant eigenvalues. Further, the number of
quadrature points and the subspace guess size needs to be chosen. Both
parameters are not trivial to choose and a method to determine them
automatically is currently in development.

!!! danger "Subspace NEVP Parameter Selection"
    Contour integral methods require careful selection of parameters.
    Thus, the methods are currently only recommended for advanced users.

### Beyn's Method

Beyn's method is a single iteration contour integral method. It is
derived from the first and second moment together. The method is
described in [^2] and is implemented in `quatrex` as `"beyn"`. The
method consists of the following steps:

- Compute the contour integral by evaluating linear systems at each
  quadrature point.
- Building the projector matrices from the contour integral using either
  a QR or SVD decomposition.
- Projecting the original system onto the subspace.
- Solving the reduced eigenvalue problem.
- Reconstructing the eigenvectors.

[^2]: Beyn, Wolf-Jürgen. "An integral method for solving nonlinear
    eigenvalue problems." Linear Algebra and its Applications 436.10
    (2012): 3839-3863.

!!! info "Parameter Selection"
    With the parameter [`use_qr`](../parameters/nevp.md#use_qr) the user
    can choose between a QR or SVD decomposition. The QR decomposition
    is faster, but leads to the contour algorithm being less robust.

!!! info "Subspace size"
    By default ([`m_0`](../parameters/obc.md#m_0) unset), the subspace
    size is estimated by counting the eigenvalues inside the annulus
    with the argument principle (see the hybrid FEAST-Beyn method
    below). The count reuses the operator inverses of the contour
    integration, so it comes at little extra cost. Setting `m_0` fixes
    the subspace size instead.

### Hybrid FEAST-Beyn Method

The accuracy of Beyn's method is limited by the number of quadrature
points. The hybrid FEAST-Beyn method[^3] (`"feast-beyn"`) uses the
result of Beyn's method as the starting point of FEAST-type residual
iterations. With the current eigenpairs $(\Lambda, \mathbf{X})$ and
the residual $\mathbf{R} = [T(\lambda_k)\mathbf{x}_k]_k$, where
$T(z) = \sum_{n=-b}^{b} z^n \hat{\mathbf{m}}_n$, the moments

$$
\begin{equation}
\mathbf{Q}_p = \frac{1}{2\pi i} \oint_\Gamma z^p
\left( \mathbf{X} - T(z)^{-1}\mathbf{R} \right)
(z\mathbf{I} - \Lambda)^{-1} \, dz, \quad p = 0, 1
\label{eq:feast_beyn}
\end{equation}
$$

are projected and solved as in Beyn's method. The operator inverses
$T(z)^{-1}$ are computed once and reused in all iterations, so every
iteration only costs matrix multiplications. In practice, far fewer
quadrature points than for Beyn's method are required.

Unless [`m_0`](../parameters/obc.md#m_0) is set, the subspace size is
chosen automatically (also for Beyn's method). The number of
eigenvalues inside the annulus is counted with the argument principle,

$$
\begin{equation}
n_\Gamma = \frac{1}{2\pi i} \oint_\Gamma
\mathrm{tr}\left( T(z)^{-1} T'(z) \right) dz,
\label{eq:eig_count}
\end{equation}
$$

and the subspace size is set to
[`subspace_factor`](../parameters/obc.md#subspace_factor)
$\times\, n_\Gamma$. Unconverged eigenvalues that are far (relative
distance [`feast_spurious_tol`](../parameters/obc.md#feast_spurious_tol))
from every eigenvalue of the previous iteration are considered spurious
and discarded.

!!! warning "Eigenvalues close to the contour"
    The eigenvalue count is only accurate if no eigenvalues lie close
    to the contour. Since propagating modes lie on the unit circle, an
    inner radius [`r_i`](../parameters/obc.md#r_i) very close to one
    leads to an unreliable count and a too small subspace. Moreover,
    single-moment contour methods cannot resolve more eigenvalues than
    the block size, which limits the outer radius
    [`r_o`](../parameters/obc.md#r_o).

[^3]: Brenneck, Julien, and Eric Polizzi. "An iterative method for
    contour-based nonlinear eigensolvers." arXiv:2007.03000 (2020).

## Eigenvalue Filtering

As previously mentioned, only propagating and decaying modes are needed.
Further, the modes should decay and propagate away from the device.

A first filtering step is done for all the modes where it is checked
that the residual is smaller than a threshold (see
[`residual_tolerance`](../parameters/obc.md#residual_tolerance) and
[`residual_normalization`](../parameters/obc.md#residual_normalization)).
This ensures that the modes are indeed eigenmodes of the system. The
identified modes are then filtered into decaying and propagating modes.

***Decaying*** modes are filtered by three criteria:

- The imaginary part of the wavevector should be negative and smaller
  than a threshold (see [`min_decay`](../parameters/obc.md#min_decay)).
  This ensures that the mode decays away from the device.
- Slowly decaying modes that are not clearly decaying are included. (see
  [`eta_decay`](../parameters/obc.md#eta_decay) and
  [`min_propagation`](../parameters/obc.md#min_propagation))
- Lastly, extra strongly decaying modes are filtered out for robustness.
  This is done by setting an upper threshold (see
  [`max_decay`](../parameters/obc.md#max_decay)) for the imaginary part
  of the wavevector.

***Propagating*** modes are filtered by two criteria:

- The absolute value of the imaginary part of the wavevector should be
  smaller than a threshold (see
  [`min_decay`](../parameters/obc.md#min_decay)). This ensures that the
  mode is propagating.
- The group velocity ($\frac{dE}{dk}$) should be large enough (see
  [`min_propagation`](../parameters/obc.md#min_propagation)) while its
  real part should be negative. For propagating modes, the imaginary
  part of the group velocity should be zero.

!!! danger "Subspace NEVP Parameter Selection"
    Manually selecting the filtering parameters is complicated. Thus,
    only advanced users should tune them. We are working on an automatic
    selection of the parameters that will be available in a future
    release.
