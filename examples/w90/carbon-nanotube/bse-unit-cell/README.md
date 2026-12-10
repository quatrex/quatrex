# Carbon nanotube: Bethe-Salpeter equation

A short run of the exciton solver for the (8, 0) carbon nanotube. The
device is built from 6 unit cells of the Wannier Hamiltonian in
`../inputs-unit-cell`, with a flat potential (`device.load_potential =
false`).

## Run

The exciton solver needs the
[`serinv`](https://github.com/vincent-maillou/serinv) package. On a CPU:

```bash
export QTX_ARRAY_MODULE=numpy
mpiexec -n 4 quatrex run quatrex_config.toml
```

This takes about two minutes with 4 ranks of 4 threads each and needs
about 3 GB of memory.

The first iteration is a GW iteration. In the second one, the
Bethe-Salpeter equation is solved with its Green's function, the kernel
statically screened with the screened interaction of the GW iteration.

## Outputs

With `outputs.exciton_absorption`, the polarizability of the tube is
written to `outputs/exciton_polarizability_1.npy` and the imaginary
part of the dielectric function to `outputs/exciton_epsilon_2_1.npy`,
both of shape (energies, 3, 3), at the energies in
`outputs/exciton_energies.npy`. The tube is along `z`.

## Limits of this setting

This setting is a quick check of the solver, not a converged result:

- The 12 exciton energies reach 1.1 eV, with the 0.1 eV spacing of the
  electron energy grid. The absorption along the tube only sets in at
  about 1 eV.
- The Bethe-Salpeter equation only gives the screened interaction at
  the exciton energies. To iterate further after the first BSE
  iteration, the exciton energies have to cover the whole electron
  energy window (`exciton.energy_window_num = 100`), which needs a GPU:
  With 12 cells and 10 iterations, this takes about three minutes on 4
  GPUs with 13 GB each.
