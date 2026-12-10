# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import pytest

from qttools import NDArray, xp
from quatrex.device.base import BaseDevice


@pytest.mark.parametrize(
    "fractional_coords, wrapped_fractional_coords, atom_cell_offsets_target, transport_ind",
    [
        (
            xp.array(
                [
                    [6, -0.01, 0.223],
                    [1.8, 2.8, 0.2],
                    [-1.8, 1.0001, -0.7],
                    [5.1, 0.2, 0],
                ]
            ),
            xp.array(
                [[6, 0.99, 0.223], [1.8, 0.8, 0.2], [-1.8, 0.0001, -0.7], [5.1, 0.2, 0]]
            ),
            xp.array([-1, 2, 1, 0], dtype=xp.int64),
            1,
        ),
        (
            xp.array([[-14.2, 3, 2]]),
            xp.array([[0.8, 3, 2]]),
            xp.array([-15], dtype=xp.int64),
            0,
        ),
        (xp.array([[0.1, 3, 0.8]]), xp.array([[0.1, 3, 0.8]]), None, 2),
    ],
)
@pytest.mark.parametrize(
    "lattice_vectors", [xp.eye(3), xp.array([[2.2, -1, 0.1], [2, 2, 2], [0, 0, 7]])]
)
@pytest.mark.filterwarnings(
    r"ignore:Some of the provided atoms in `structure.xyz` are not located within the unit cell:UserWarning"
)
def test_wrap_structure_to_unit_cell(
    fractional_coords: NDArray,
    wrapped_fractional_coords: NDArray,
    atom_cell_offsets_target: NDArray | None,
    lattice_vectors: NDArray,
    transport_ind: int,
):
    """
    Dimensions:
        fractional_coords[atom, lattice vector]
        wrapped_fractional_coords[atom, lattice vector]
        atom_cell_offsets_target[atom]
        lattice_vectors[lattice vector, dim]
    """

    # coords[atom, dim]
    coords = sum(
        fractional_coords[:, i, xp.newaxis] * lattice_vectors[xp.newaxis, i, :]
        for i in range(3)
    )

    wrapped_coords, atom_cell_offsets = BaseDevice._wrap_structure_to_unit_cell(
        coords, lattice_vectors, transport_ind
    )

    wrapped_coords_target = sum(
        wrapped_fractional_coords[:, i, xp.newaxis] * lattice_vectors[xp.newaxis, i, :]
        for i in range(3)
    )

    assert xp.allclose(wrapped_coords, wrapped_coords_target)
    if atom_cell_offsets_target is None:
        assert atom_cell_offsets is None
    else:
        assert xp.all(atom_cell_offsets == atom_cell_offsets_target)
