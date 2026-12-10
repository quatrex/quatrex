# The Bethe-Salpeter Equation

The GW approximation of the [NEGF formalism](negf.md) screens the
Coulomb interaction with independent electron-hole pairs. An electron
and a hole attract each other, though, and can form bound pairs:
*excitons*. They show up as peaks in the absorption below the
quasi-particle gap, and they change the screening. Both are described
by the Bethe-Salpeter equation (BSE) for the two-particle correlation
function $\mathbf{L}$.

In `quatrex`, the BSE takes the place of the polarization in the
self-consistent loop: Instead of the screened Coulomb interaction of
independent pairs, the GW self-energy is computed with the screened
interaction of interacting pairs.

!!! warning "Experimental"
    The exciton solver is under development. The conventions and the
    parameters on this page may still change.

## Pair Basis

The correlation function $\mathbf{L}_{(ij),(kl)}$ has four orbital
indices. In a basis of localized orbitals, it is not necessary to keep
all the pairs $(ij)$ of an electron in orbital $i$ and a hole in
orbital $j$: `quatrex` keeps the pairs of orbitals
within the interaction cutoff of each other. The cutoff is the largest
distance between the electron and the hole of a pair. This is how far
the correlation is computed and stored in `quatrex`. This is a convergence
parameter of simulation.

The pairs are ordered such that the *diagonal* pairs $(ii)$ come first,
followed by the off-diagonal pairs, sorted along the transport
direction. In this ordering, the matrices in the pair basis are
block-tridiagonal with an arrowhead (BTA):

$$
\mathbf{L} = \begin{pmatrix}
\mathbf{L}_{00} & \mathbf{L}_{01} & \mathbf{L}_{02} & \mathbf{L}_{03} &
\cdots \\
\mathbf{L}_{10} & \mathbf{L}_{11} & \mathbf{L}_{12} & & \\
\mathbf{L}_{20} & \mathbf{L}_{21} & \mathbf{L}_{22} & \mathbf{L}_{23} &
\\
\mathbf{L}_{30} & & \mathbf{L}_{32} & \mathbf{L}_{33} & \ddots \\
\vdots & & & \ddots & \ddots
\end{pmatrix}
$$

The first block, the *tip* of the arrow, contains the diagonal pairs.
It is the only part of $\mathbf{L}$ that is needed in the end, since
the density of the electrons only involves diagonal pairs.

!!! info "Size of the pair basis"
    With $N$ orbitals that each have $n$ orbitals within the cutoff,
    there are $N n$ pairs, and each of them is coupled to about $n^2$
    other pairs. The memory of the exciton solver thus grows with the
    third power of the number of neighbors. The shape of the cutoff is
    set with
    [`interaction_cutoff_shape`](../parameters/device.md#interaction_cutoff_shape):
    For devices with a large cross-section, the `"sphere"` shape gives
    a much smaller pair basis than the default `"box"` shape, which
    pairs an orbital with the whole cross-section of the device within
    the cutoff along the transport direction.

## Non-Interacting Pairs

Without an interaction between the electron and the hole, the
correlation function is the product of two Green's functions,

$$
\mathbf{L}^{0,>}_{(ij),(kl)}(\omega) = -\frac{i}{2\pi} \int
\mathbf{G}^{>}_{ik}(E + \omega) \, \mathbf{G}^{<}_{lj}(E) \;dE, \qquad
\mathbf{L}^{0,<}_{(ij),(kl)}(\omega) = -\frac{i}{2\pi} \int
\mathbf{G}^{<}_{ik}(E + \omega) \, \mathbf{G}^{>}_{lj}(E) \;dE.
$$

This is the pair propagator of one spin. Restricted to the diagonal
pairs, it is the polarization of the [GW
approximation](negf.md#screened-coulomb-interaction) for one spin. As
for the polarization, the convolution is computed with a fast Fourier
transform, on the energy grid of the electrons. The exciton energies
$\omega$ therefore start at zero and have the spacing of the electron
energy grid. Their number is set with
[`energy_window_num`](../parameters/exciton.md#energy_window_num).

The retarded pair propagator follows from the lesser and greater ones.
Its skew-hermitian part is half of their difference
$\mathbf{D} = \mathbf{L}^{0,>} - \mathbf{L}^{0,<}$, and its hermitian
part is the Hilbert transform of that difference,

$$
\mathbf{L}^{0,R}(\omega) = \frac{1}{2} \mathbf{D}(\omega) +
\frac{i}{2\pi} \, \mathcal{P} \!\! \int
\frac{\mathbf{D}(\omega')}{\omega - \omega'} \;d\omega'.
$$

The negative energies in this integral are obtained from the symmetry
$\mathbf{L}^{0,>}(-\omega) = -\left[\mathbf{L}^{0,<}(\omega)\right]^*$.

!!! info "Broadening"
    On a finite energy grid, a bound exciton is a pole between two grid
    points. The pair propagators can be broadened with a Lorentzian of
    the width [`eta`](../parameters/exciton.md#eta), which should be of
    the order of the energy spacing.

## Kernel

The interaction between the electron and the hole enters through the
kernel $\mathbf{K}$ of the BSE,

$$
\mathbf{L}^R(\omega) = \mathbf{L}^{0,R}(\omega) +
\mathbf{L}^{0,R}(\omega) \, \mathbf{K} \, \mathbf{L}^R(\omega).
$$

The kernel has two parts,

$$
\mathbf{K}_{(ij),(kl)} = n_s \, \delta_{ij} \delta_{kl} \,
\mathbf{V}_{ik} - \delta_{ik} \delta_{jl} \, \mathbf{W}_{ij}.
$$

- The first part, the exchange term, is the bare Coulomb interaction
  $\mathbf{V}$ between the densities of two diagonal pairs. It is
  responsible for the screening. A pair of one spin interacts with the
  pairs of both spins, hence the spin degeneracy $n_s = 2$.
- The second part, the direct term, is the attraction between the
  electron and the hole of a pair by the screened interaction
  $\mathbf{W}$. It is diagonal in the pair basis and does not couple
  the two spins. This part binds the excitons.

With the exchange term alone, the diagonal pairs decouple from the
others and the BSE reduces to the random phase approximation of GW.
The terms in the kernel are selected with
[`kernel_terms`](../parameters/exciton.md#kernel_terms), which
includes both by default.

!!! note "Static screening"
    The kernel does not depend on the energy: The interaction between
    the electron and the hole is screened statically, with
    $\mathbf{W}^R(\omega = 0)$. It is computed from the lesser and
    greater screened interactions of the previous SCBA iteration with
    the Kramers-Kronig relation,

    $$
    \mathbf{W}^R(0) = \mathbf{V} - \frac{i}{2\pi} \, \mathcal{P} \!\!
    \int \frac{\mathbf{W}^{>}(\omega') -
    \mathbf{W}^{<}(\omega')}{\omega'} \;d\omega'.
    $$

!!! note "Long-range bare interaction"
    A Coulomb matrix that is truncated at the interaction cutoff is in
    general not positive semi-definite, which leads to spurious poles
    of the response and to negative spectral weight. With
    [`long_range_coulomb`](../parameters/exciton.md#long_range_coulomb),
    which is the default, the bare interaction between the diagonal
    pairs is therefore not truncated. The screened interaction of the
    kernel still has the sparsity pattern of the Green's function.

## Solution

Only the tip of the correlation function is needed, the response
between diagonal pairs

$$
\mathbf{P}^{R}_{ij}(\omega) = \mathbf{L}^{R}_{(ii),(jj)}(\omega), \qquad
\mathbf{P}^{\lessgtr}_{ij}(\omega) =
\mathbf{L}^{\lessgtr}_{(ii),(jj)}(\omega).
$$

With $\mathbf{X}^R = \left[\mathbf{I} - \mathbf{L}^{0,R}
\mathbf{K}\right]^{-1}$, the solution of the BSE and of the
corresponding Keldysh equation is

$$
\mathbf{L}^R = \mathbf{X}^R \, \mathbf{L}^{0,R}, \qquad
\mathbf{L}^{\lessgtr} = \mathbf{X}^R \, \mathbf{L}^{0,\lessgtr}
\left[\mathbf{X}^R\right]^{\dagger}.
$$

The matrix $\mathbf{I} - \mathbf{L}^{0,R} \mathbf{K}$ has the BTA
structure of the pair basis. A selected inversion gives the blocks of
$\mathbf{X}^R$ that are needed for the tip of $\mathbf{L}$, without
computing the whole inverse. `quatrex` uses the
[`serinv`](https://github.com/vincent-maillou/serinv) library for this.

!!! info "Parallelization and memory"
    The exciton energies are distributed over the MPI ranks, and every
    rank solves the BSE for its energies. The pair propagators are
    distributed, so that their memory per rank goes down with the number
    of ranks. The dense blocks of the selected inversion are not: Their
    size is the number of pairs in a block along the transport
    direction, which grows with the cross-section of the device and
    with the cutoff.

!!! warning "Limitations"
    The exciton solver does not support k-points, symmetric storage of
    the matrices, or devices that are distributed over their blocks.
    There are no open boundary conditions for the pairs: The pairs of
    the device are not coupled to pairs in the contacts.

## Screened Interaction and Self-Consistency

The density response of the electrons is the response of both spins,
$\boldsymbol{\chi} = n_s \mathbf{P}$. The screened Coulomb interaction
follows from it without another inversion,

$$
\mathbf{W}^{\lessgtr}(\omega) = n_s \, \mathbf{V} \,
\mathbf{P}^{\lessgtr}(\omega) \, \mathbf{V}^{\dagger},
$$

and enters the [GW
self-energy](negf.md#screened-coulomb-interaction) like the screened
interaction of the polarization.

The exciton solver is switched on with
[`exciton`](../parameters/scba.md#exciton). The first SCBA iterations
are GW iterations. From the iteration
[`start_iteration`](../parameters/exciton.md#start_iteration) on, the
screened interaction is computed with the BSE, with a kernel that is
statically screened by the previous iteration.

!!! danger "Exciton energies and self-consistency"
    The BSE only gives the screened interaction at the exciton
    energies. If they do not cover the whole range of energy
    differences of the electron energy window, the self-energy of the
    iterations after a BSE iteration misses the screening at higher
    energies, e.g. the plasmons, and the bands shift. In this case, the
    BSE should only be solved in the last SCBA iteration, on top of
    converged GW iterations.

## Absorption

The retarded response gives the optical absorption of the device. The
dipole that an electric field $\mathbf{E}(\omega)$ induces is
$\mathbf{d} = 4\pi\varepsilon_0 \, \boldsymbol{\alpha} \, \mathbf{E}$
with the polarizability

$$
\boldsymbol{\alpha}_{ab}(\omega) = -\frac{e^2}{4\pi\varepsilon_0}
\sum_{ij} r^a_i \, \boldsymbol{\chi}^R_{ij}(\omega) \, r^b_j,
$$

where $r^a_i$ is the position of orbital $i$ along the direction $a$.
The imaginary part of the macroscopic dielectric function is

$$
\varepsilon_2(\omega) = \frac{4\pi}{\Omega} \, \mathrm{Im} \,
\boldsymbol{\alpha}(\omega)
$$

with the volume $\Omega$ of the box of the device. Both are written
with the output option
[`exciton_absorption`](../parameters/outputs.md#exciton_absorption),
and the response $\mathbf{P}^R$ itself with
[`exciton_response`](../parameters/outputs.md#exciton_response).

!!! note "Wires and ribbons"
    The volume of the box includes the vacuum around a wire, a tube or
    a ribbon. Only the shape of $\varepsilon_2$ is meaningful for them,
    the polarizability is the better quantity.

Because the bare interaction is part of the kernel,
$\boldsymbol{\chi}$ is the response to the external field. It includes
the depolarization of a finite device, as it is measured in the
absorption of an isolated nanostructure.
