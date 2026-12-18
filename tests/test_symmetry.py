import gemmi
import numpy as np
import pytest

from rapd3_strategy.model import model_from_cell, rotation
from rapd3_strategy.predict import Recording
from rapd3_strategy.reflections import Enumerated
from rapd3_strategy.symmetry import (
    candidates,
    given_rotations,
    indexed_rotations,
    lattice_of,
    lowest_point_group,
    metric_rotations,
    point_group_name,
)

TURNED = rotation([0.2, 0.9, -0.4], 23.0)

CASES = [
    ("P 1", (50, 60, 70, 80, 95, 105)),
    ("C 1 2 1", (90, 50, 60, 90, 110, 90)),
    ("P 21 21 21", (50, 60, 70, 90, 90, 90)),
    ("F 2 2 2", (50, 60, 70, 90, 90, 90)),
    ("I 41", (60, 60, 90, 90, 90, 90)),
    ("P 43 21 2", (60, 60, 90, 90, 90, 90)),
    ("R 3", (110, 110, 67, 90, 90, 120)),
    ("R 3 2", (110, 110, 67, 90, 90, 120)),
    ("P 61 2 2", (60, 60, 90, 90, 90, 120)),
    ("I 21 3", (78, 78, 78, 90, 90, 90)),
    ("F 4 3 2", (120, 120, 120, 90, 90, 90)),
]


@pytest.mark.parametrize(("space_group", "cell"), CASES)
def test_unique_reflections_match_gemmi(space_group, cell):
    model = model_from_cell(cell, space_group, TURNED)
    lattice = lattice_of(model)
    ops = indexed_rotations(model, lattice)
    sg = gemmi.SpaceGroup(space_group)
    assert point_group_name(ops) == sg.point_group_hm()
    units = Enumerated(model, lattice, 3.0, 0.0, Recording.ideal()).units(ops)
    cell_ = gemmi.UnitCell(*cell)
    every = gemmi.make_miller_array(cell_, sg, 3.0, unique=True)
    # gemmi also leaves out reflections absent through screw axes, a few axial ones, and
    # reflections exactly at d_min may fall either side by rounding.
    assert len(every) - 5 <= units.n <= len(every) * 1.01 + 30
    centric = sg.operations().centric_flag_array(every)
    anomalous = 2 * len(every) - int(centric.sum())
    assert anomalous - 10 <= units.halves.sum() <= anomalous * 1.01 + 60


def test_anomalous_counts_friedel_mates_apart():
    model = model_from_cell((50, 60, 70, 90, 90, 90), "P 2 2 2", TURNED)
    lattice = lattice_of(model)
    units = Enumerated(model, lattice, 3.0, 0.0, Recording.ideal()).units(
        indexed_rotations(model, lattice)
    )
    # In 222 the centric reflections (hk0, h0l, 0kl) have no separate Friedel mate.
    assert units.n < units.halves.sum() < 2 * units.n


@pytest.mark.parametrize(
    ("space_group", "cell", "metric", "lowest"),
    [
        ("P 1", (50, 60, 70, 80, 95, 105), "1", "1"),
        ("P 1", (50, 60, 70, 90, 90, 90), "222", "222"),
        ("P 1", (60, 60, 70, 90, 90, 90), "422", "4"),
        ("P 1", (60, 60, 70, 90, 90, 120), "622", "6"),
        ("R 3", (110.3, 110.3, 67.5, 90, 90, 120), "432", "23"),
        ("I 2 3", (78, 78, 78, 90, 90, 90), "432", "23"),
    ],
)
def test_metric_symmetry(space_group, cell, metric, lowest):
    model = model_from_cell(cell, space_group, TURNED)
    lattice = lattice_of(model)
    ops = metric_rotations(lattice.primitive)
    assert point_group_name(ops) == metric
    assert point_group_name(lowest_point_group(ops)) == lowest


def test_tolerance_decides_a_nearly_cubic_cell():
    model = model_from_cell((78, 78, 79, 90, 90, 90), "I 2 2 2", TURNED)
    lattice = lattice_of(model)
    assert point_group_name(metric_rotations(lattice.primitive, 0.03)) == "432"
    assert point_group_name(metric_rotations(lattice.primitive, 0.005)) == "422"


def test_candidates_are_lowest_first_and_distinct():
    model = model_from_cell((110.3, 110.3, 67.5, 90, 90, 120), "R 3", TURNED)
    found = candidates(model, lattice_of(model))
    assert [c.point_group for c in found] == ["3", "23", "432"]
    assert [c.roles for c in found] == [("indexed",), ("metric-lowest",), ("metric-highest",)]
    assert found[1].misfit < 0.001
    assert all(c.crystal_system for c in found)


def test_operators_keep_reflection_lengths():
    model = model_from_cell((60, 60, 90, 90, 90, 120), "P 61 2 2", TURNED)
    lattice = lattice_of(model)
    a = lattice.reciprocal
    h = np.array([3, -1, 2])
    for k in metric_rotations(lattice.primitive):
        assert np.linalg.norm(a @ k @ h) == pytest.approx(np.linalg.norm(a @ h))


def test_given_space_group_is_placed_on_the_lattice():
    model = model_from_cell((60, 60, 90, 90, 90, 90), "P 1", TURNED)
    lattice = lattice_of(model)
    metric = metric_rotations(lattice.primitive)
    indexed = indexed_rotations(model, lattice)
    assert point_group_name(given_rotations("P 43 21 2", metric, indexed)) == "422"
    assert point_group_name(given_rotations("P 41", metric, indexed)) == "4"
    with pytest.raises(ValueError, match="more than one"):
        given_rotations("P 1 21 1", metric, indexed)  # which of the three two-folds?
    with pytest.raises(ValueError, match="cannot have"):
        given_rotations("P 21 3", metric, indexed)


def test_candidates_merge_roles_and_add_p1():
    model = model_from_cell((78, 78, 78, 90, 90, 90), "I 2 3", TURNED)
    found = candidates(model, lattice_of(model), space_group="I 21 3", triclinic=True)
    assert [c.point_group for c in found] == ["1", "23", "432"]
    assert found[1].roles == ("indexed", "given", "metric-lowest")
