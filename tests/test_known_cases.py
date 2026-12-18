"""Rotation ranges with known answers, from crystals built from a cell and orientation.

With the beam perpendicular to the spindle and every diffracted beam recorded:

- a rotation of 180 degrees records every reflection or its Friedel mate (P1);
- an n-fold axis along the spindle repeats the pattern every 360/n degrees, so with
  Friedel mates merged 360/n degrees is enough for even n, and 180/n for odd n;
- two-fold axes across the spindle halve that again, from a start aligned with them.

The ranges below are those of Dauter (1999) Acta Cryst. D55, 1703-1717, Table 1:
the smallest total rotation for a complete native data set, from the right start.
"""

import numpy as np
import pytest

from rapd3_strategy.geometry import Settings, geometry
from rapd3_strategy.model import model_from_cell, rotation
from rapd3_strategy.predict import Recording

RANDOM = rotation([0.3, -0.5, 0.8], 37.0)
B_ON_SPINDLE = rotation([0, 0, 1], -90.0)  # b, along y, turned onto x
C_ON_SPINDLE = rotation([0, 1, 0], 90.0)  # c, along z, turned onto x

D_MIN = 3.0


def _indexed(model, **kw):
    settings = Settings(d_min=D_MIN, recording=Recording.ideal(), step=2.0, policy="likely", **kw)
    return geometry(model, settings).role("indexed")


def _range_to_full(sweep, start_index):
    """Smallest tabulated range reaching the full-turn completeness (within 0.1%)."""
    row = sweep.curve[start_index]
    return float(sweep.widths[np.argmax(row >= sweep.max_completeness - 1e-3)])


def _ranges(sweep):
    return [_range_to_full(sweep, i) for i in range(len(sweep.starts))]


@pytest.mark.parametrize(
    ("space_group", "cell", "orientation", "point_group", "known"),
    [
        ("P 1", (50, 60, 70, 80, 95, 105), RANDOM, "1", 180),
        ("P 1 2 1", (50, 60, 70, 90, 105, 90), B_ON_SPINDLE, "2", 180),
        ("P 2 2 2", (50, 60, 70, 90, 90, 90), None, "222", 90),
        ("P 4", (60, 60, 70, 90, 90, 90), C_ON_SPINDLE, "4", 90),
        ("P 4 2 2", (60, 60, 70, 90, 90, 90), C_ON_SPINDLE, "422", 45),
        ("P 3", (60, 60, 70, 90, 90, 120), C_ON_SPINDLE, "3", 60),
        ("P 6", (60, 60, 70, 90, 90, 120), C_ON_SPINDLE, "6", 60),
        ("P 6 2 2", (60, 60, 70, 90, 90, 120), C_ON_SPINDLE, "622", 30),
    ],
)
def test_native_range_matches_dauter(space_group, cell, orientation, point_group, known):
    result = _indexed(model_from_cell(cell, space_group, orientation))
    assert result.candidate.point_group == point_group
    ranges = _ranges(result.native)
    # From the right start, the known range is enough ...
    assert min(ranges) <= known + 0.5
    # ... and not much less is (reflections close to the Ewald sphere's edge need less).
    assert min(ranges) >= 0.75 * known


@pytest.mark.parametrize(
    ("space_group", "cell", "known"),
    [
        ("P 1", (50, 60, 70, 80, 95, 105), 180),
        ("P 4", (60, 60, 70, 90, 90, 90), 90),
        ("P 6", (60, 60, 70, 90, 90, 120), 60),
    ],
)
def test_axis_along_spindle_is_enough_from_any_start(space_group, cell, known):
    orientation = RANDOM if space_group == "P 1" else C_ON_SPINDLE
    result = _indexed(model_from_cell(cell, space_group, orientation))
    assert max(_ranges(result.native)) <= known + 0.5


def test_two_fold_off_the_spindle_needs_the_right_start():
    # 222 with a along the spindle: 90 degrees from a start aligned with b or c, more
    # from a start between them.
    result = _indexed(model_from_cell((50, 60, 70, 90, 90, 90), "P 2 2 2"))
    ranges = _ranges(result.native)
    assert min(ranges) <= 90.5
    assert max(ranges) > 150


def test_anomalous_p1_needs_more_than_native():
    result = _indexed(model_from_cell((50, 60, 70, 80, 95, 105), "P 1", RANDOM))
    best = result.native.best
    assert result.anomalous.curve[best, 360] < result.anomalous.max_completeness - 0.05
    assert min(_ranges(result.anomalous)) > 200


def test_blind_region_keeps_full_turn_below_target():
    model = model_from_cell((50, 60, 70, 80, 95, 105), "P 1", RANDOM)
    s = _indexed(model, target=0.995).native
    assert 0.98 < s.max_completeness < 0.995
    assert not s.target_reached
    assert s.effective_target == pytest.approx(0.995 * s.max_completeness)
    assert np.isfinite(s.min_range).all()
