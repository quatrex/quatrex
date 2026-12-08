# 5-AGNR: Bethe-Salpeter equation

Excitons of the undoped 5-AGNR from the Bethe-Salpeter equation (BSE),
with the tight-binding model and the Ohno interaction of `quatrex.tb`.

## Inputs

The inputs in `../inputs-bse` are 24 unit cells (240 orbitals, 102 Å) of
the ribbon:

```python
from quatrex.tb import armchair_graphene_nanoribbon

model = armchair_graphene_nanoribbon(num_dimer_lines=5, num_cells=24)
model.write("inputs-bse")
```

The band gap of the model is 0.314 eV, see `summary.json`.

## Run

```bash
quatrex run quatrex_config.toml
```

The config is a coarse and short setting: an electron energy grid of
0.1 eV, 11 exciton energies up to 1 eV, one GW iteration and one
iteration in which the BSE is solved with its Green's function, the
kernel statically screened with the screened interaction of the GW
iteration. On a CPU, it takes about three and a half minutes with 4 MPI
ranks and needs about 4 GB of memory:

```bash
export QTX_ARRAY_MODULE=numpy
mpiexec -n 4 quatrex run quatrex_config.toml
```

This checks that the solver runs, the spectra are not converged. For
the results below, use `electron.energy_window_num = 901`,
`scba.max_iterations = 9`, `exciton.start_iteration = 8`,
`exciton.energy_window_num = 41` and `exciton.eta = 0.02`, which needs
a GPU with about 47 GB of memory. The eight GW iterations converge the
gap to 0.54 eV around -1.4 eV, which is where the Fermi level of the
contacts is.

The BSE only gives the screened interaction at the exciton energies, so
the self-energy of an iteration after a BSE iteration would miss the
screening at higher energies outside of the exciton energies, however 
including higher energies makes the simulation more expensive. This is 
why the BSE is only solved in the last iteration.

## Absorption

With the fine setting and `outputs.exciton_absorption`, the polarizability of the ribbon is
written to `exciton_polarizability_8.npy` and the imaginary part of the
dielectric function to `exciton_epsilon_2_8.npy`, at the energies in
`exciton_energies.npy`. Along the ribbon, the imaginary part of the
polarizability is small below the gap and sets in sharply at 0.54 eV to
0.56 eV, the gap of the GW iterations on the energy grid. The grid and
the broadening `eta` of 0.02 eV do not resolve an exciton peak that is
separate from this onset.
