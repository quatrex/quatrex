# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Includes main post-processing functions."""

import re
from pathlib import Path

import numpy as np
import scipy.sparse as sps

from qttools.comm import comm
from quatrex.core.config import QuatrexConfig

_RANK_FILE_PATTERN = re.compile(r"^orbital_current_matrix_(\d+)\.npz$")


def combine_bond_currents(config: QuatrexConfig) -> Path | None:
    """Combines and unsymmetrizes distributed bond current matrices.

    Loads all per-rank upper-triangular ``orbital_current_matrix_<rank>.npz``
    files from ``config.output_dir``, stacks them vertically, reconstructs the
    full antisymmetric matrix ``J = J_upper - J_upper.T``, and writes the
    result to ``orbital_current_matrix.npz``.

    Parameters
    ----------
    config : QuatrexConfig
        The main quatrex configuration.

    Returns
    -------
    Path | None
        Path to the combined ``orbital_current_matrix.npz`` file, or ``None``
        if bond currents were not enabled.

    """
    if not config.outputs.bond_currents:
        return None

    output_dir = Path(config.output_dir)
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir}")

    rank_files: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        match = _RANK_FILE_PATTERN.match(path.name)
        if match is not None:
            rank_files.append((int(match.group(1)), path))

    if not rank_files:
        raise FileNotFoundError(
            f"No distributed bond current matrices ('orbital_current_matrix_<rank>.npz') "
            f"found in {output_dir}."
        )

    rank_files.sort(key=lambda item: item[0])
    ranks = [rank for rank, _ in rank_files]
    expected_ranks = list(range(len(rank_files)))
    if ranks != expected_ranks:
        raise FileNotFoundError(
            f"Expected contiguous rank files {expected_ranks} in {output_dir}, "
            f"but found ranks {ranks}."
        )

    blocks = [sps.load_npz(path).tocsr() for _, path in rank_files]
    j_upper = sps.vstack(blocks, format="csr")

    if j_upper.shape[0] != j_upper.shape[1]:
        raise ValueError(
            f"Combined bond current matrix must be square, got shape {j_upper.shape}."
        )

    if config.electron.solver.order == "nested_dissection":
        perm_path = output_dir / "orbital_perm.npy"
        if not perm_path.exists():
            raise FileNotFoundError(
                f"Nested dissection ordering is configured, but permutation "
                f"file '{perm_path}' was not found."
            )
        orbital_perm = np.load(perm_path)
        if orbital_perm.shape != (j_upper.shape[0],):
            raise ValueError(
                f"Expected orbital permutation of shape ({j_upper.shape[0]},), "
                f"got {orbital_perm.shape}."
            )
        j_coo = j_upper.tocoo()
        j_upper = sps.coo_matrix(
            (j_coo.data, (orbital_perm[j_coo.row], orbital_perm[j_coo.col])),
            shape=j_upper.shape,
        ).tocsr()

    j_full = (j_upper - j_upper.T).tocsr()
    j_full.sort_indices()

    out_path = output_dir / "orbital_current_matrix.npz"
    sps.save_npz(out_path, j_full)
    return out_path


def post_process(config: QuatrexConfig) -> None:
    """Main function for post-processing.

    The functionality includes the following:
    - Combining and unsymmetrizing distributed bond current matrices if
      enabled in the configuration and bond currents were computed.

    Parameters
    ----------
    config : QuatrexConfig
        The main quatrex configuration.

    """
    if comm.size > 1:
        raise ValueError(
            "Post-processing can only be performed on a single process. "
            "Please run the post-processing step on a single rank after "
            "the parallel simulation completes."
        )

    if config.post_process.combine_bond_currents and config.outputs.bond_currents:
        combine_bond_currents(config)
