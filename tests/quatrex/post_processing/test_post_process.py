# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sps

from quatrex.post_processing import combine_bond_currents, post_process


def _make_mock_config(
    output_dir: Path,
    bond_currents: bool = True,
    combine: bool = True,
    order: str | None = "none",
):
    return SimpleNamespace(
        output_dir=output_dir,
        outputs=SimpleNamespace(bond_currents=bond_currents),
        post_process=SimpleNamespace(combine_bond_currents=combine),
        electron=SimpleNamespace(solver=SimpleNamespace(order=order)),
    )


@pytest.mark.mpi_skip()
def test_combine_bond_currents_unsymmetrizes(tmp_path: Path):
    """Test that combine_bond_currents() correctly combines distributed
    row blocks of an antisymmetric sparse matrix into a single
    antisymmetric sparse matrix."""
    rng = np.random.default_rng(42)
    n = 30
    row_offsets = [0, 10, 22, n]

    # Build a random upper-triangular sparse matrix with zero diagonal.
    raw = sps.random(n, n, density=0.3, format="csr", random_state=rng)
    j_upper = sps.triu(raw, k=1, format="csr")
    expected_full = (j_upper - j_upper.T).tocsr()
    expected_full.sort_indices()

    # Save distributed row blocks as orbital_current_matrix_<rank>.npz.
    for rank in range(len(row_offsets) - 1):
        block = j_upper[row_offsets[rank] : row_offsets[rank + 1], :]
        sps.save_npz(tmp_path / f"orbital_current_matrix_{rank}.npz", block)

    config = _make_mock_config(tmp_path, bond_currents=True, combine=True)
    out_path = combine_bond_currents(config)

    assert out_path == tmp_path / "orbital_current_matrix.npz"
    assert out_path.exists()

    loaded = sps.load_npz(out_path).tocsr()
    assert loaded.shape == (n, n)
    assert np.allclose(loaded.toarray(), expected_full.toarray())
    # Strictly antisymmetric with zero diagonal.
    assert np.max(np.abs((loaded + loaded.T).toarray())) == 0.0
    assert np.max(np.abs(loaded.diagonal())) == 0.0


@pytest.mark.mpi_skip()
@pytest.mark.parametrize(
    "bond_currents,combine",
    [(False, True), (True, False), (False, False)],
)
def test_post_process_skips_when_disabled(
    tmp_path: Path,
    bond_currents: bool,
    combine: bool,
):
    """Test that post_process() does not attempt to combine bond currents
    when either the bond_currents output is disabled or the combine option is disabled.
    """
    config = _make_mock_config(tmp_path, bond_currents=bond_currents, combine=combine)
    # Should succeed without requiring any files to exist.
    post_process(config)
    assert not (tmp_path / "orbital_current_matrix.npz").exists()


@pytest.mark.mpi_skip()
def test_combine_bond_currents_nested_dissection(tmp_path: Path):
    """Test that combine_bond_currents() restores the original orbital
    ordering when nested dissection was used."""
    rng = np.random.default_rng(123)
    n = 30
    row_offsets = [0, 10, 22, n]

    # Build a random antisymmetric matrix in the original ordering.
    raw = sps.random(n, n, density=0.3, format="csr", random_state=rng)
    orig_upper = sps.triu(raw, k=1, format="csr")
    expected_full = (orig_upper - orig_upper.T).tocsr()
    expected_full.sort_indices()

    # Permute into nested dissection ordering and keep upper triangle.
    orbital_perm = rng.permutation(n)
    permuted_full = expected_full[orbital_perm, :][:, orbital_perm].tocsr()
    permuted_upper = sps.triu(permuted_full, k=1, format="csr")

    for rank in range(len(row_offsets) - 1):
        block = permuted_upper[row_offsets[rank] : row_offsets[rank + 1], :]
        sps.save_npz(tmp_path / f"orbital_current_matrix_{rank}.npz", block)

    config = _make_mock_config(
        tmp_path, bond_currents=True, combine=True, order="nested_dissection"
    )

    # Missing orbital_perm.npy should raise FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="orbital_perm.npy"):
        combine_bond_currents(config)

    # With orbital_perm.npy saved, the original ordering is recovered.
    np.save(tmp_path / "orbital_perm.npy", orbital_perm)
    out_path = combine_bond_currents(config)

    assert out_path == tmp_path / "orbital_current_matrix.npz"
    loaded = sps.load_npz(out_path).tocsr()
    assert loaded.shape == (n, n)
    assert np.allclose(loaded.toarray(), expected_full.toarray())
    assert np.max(np.abs((loaded + loaded.T).toarray())) == 0.0
    assert np.max(np.abs(loaded.diagonal())) == 0.0
