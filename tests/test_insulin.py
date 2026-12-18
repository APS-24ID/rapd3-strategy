"""The insulin example: cubic I2(1)3, a = 78 Å, indexed by DIALS from two 1-degree wedges
90 degrees apart on an EIGER2 16M. ``insulin_cI.expt`` is the cubic setting,
``insulin_hR.expt`` the rhombohedral one DIALS recommended from so little data."""

import json
from pathlib import Path

import numpy as np
import pytest

from rapd3_strategy.cli import main
from rapd3_strategy.geometry import geometry
from rapd3_strategy.model import read_expt
from rapd3_strategy.predict import lattice_points, observations, rotation_angles
from rapd3_strategy.symmetry import lattice_of

FIXTURES = Path(__file__).parent / "fixtures"
CUBIC = FIXTURES / "insulin_cI.expt"
RHOMBOHEDRAL = FIXTURES / "insulin_hR.expt"


def test_reads_the_snapshot():
    m = read_expt(CUBIC)
    assert m.space_group == "I 2 3"
    assert m.cell[0] == pytest.approx(78.0, abs=0.1)
    assert m.wavelength == pytest.approx(0.9537, abs=1e-4)
    assert m.axis == pytest.approx([1.0, 0.0, 0.0], abs=0.01)
    assert (m.scan_start, m.scan_width) == pytest.approx((0.0, 1.0))
    assert read_expt(CUBIC, experiment=1).scan_start == pytest.approx(90.0)
    assert read_expt(RHOMBOHEDRAL).space_group == "R 3:H"


def test_predictions_match_dials():
    """DIALS predicted 1,017,951 reflections to 1.2 Å in a full turn on this detector,
    which reaches 1.35 Å at its nearest edge; the fixture keeps the count and 400 of
    them with their angles."""
    ref = json.loads((FIXTURES / "insulin_cI_dials_predictions.json").read_text())
    m = read_expt(CUBIC)
    lattice = lattice_of(m)
    hkl, _ = lattice_points(lattice, ref["d_min"], margin=0.0)
    assert len(observations(m, lattice, hkl).phi) == ref["n_predicted"]
    sample = np.array(ref["sample"])
    angles = rotation_angles(m, lattice, lattice.to_primitive_hkl(sample[:, :3]))
    diff = np.abs((angles - sample[:, 3:4] + 180.0) % 360.0 - 180.0).min(axis=1)
    assert diff.max() < 1e-3


@pytest.fixture(scope="module")
def cubic():
    return geometry(read_expt(CUBIC), d_min=2.0, step=2.0)


@pytest.fixture(scope="module")
def rhombohedral():
    return geometry(read_expt(RHOMBOHEDRAL), d_min=2.0, step=2.0)


def _by_point_group(result):
    return {r.candidate.point_group: r for r in result.results}


def test_cubic_setting(cubic):
    groups = _by_point_group(cubic)
    assert list(groups) == ["23", "432"]
    assert cubic.assumed == "indexed"
    native = groups["23"].native
    assert native.max_completeness == pytest.approx(1.0)
    # Far less than 90 degrees: about 21 for 99% native, 32 anomalous.
    assert 15 < native.min_range[native.best] < 30
    anomalous = groups["23"].anomalous
    assert 25 < anomalous.min_range[anomalous.best] < 40
    assert groups["432"].native.min_range.min() < native.min_range.min()


def test_rhombohedral_setting_reports_the_cubic_options(rhombohedral, cubic):
    groups = _by_point_group(rhombohedral)
    assert list(groups) == ["3", "23", "432"]
    assert rhombohedral.assumed == "indexed"
    assert groups["3"].candidate.name == "indexed"
    assert groups["23"].candidate.name == "metric-lowest"
    # The same lattice gives the same cubic answer from either setting.
    same = _by_point_group(cubic)
    for pg in ("23", "432"):
        a, b = groups[pg].native, same[pg].native
        assert a.n_unique == b.n_unique
        assert a.min_range.min() == pytest.approx(b.min_range.min(), abs=1.0)
    # Assuming R3 when the crystal is cubic costs rotation, but is safe.
    assert groups["3"].native.min_range.min() > 2 * groups["23"].native.min_range.min()


def test_cli_writes_json(tmp_path, capsys):
    out = tmp_path / "geometry.json"
    assert main(["geometry", str(RHOMBOHEDRAL), "--d-min", "2.5", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "metric-lowest" in text and "best start" in text
    doc = json.loads(out.read_text())
    assert doc["assumed"] == "indexed"
    assert [s["point_group"] for s in doc["symmetries"]] == ["3", "23", "432"]
    assert [s["assumed"] for s in doc["symmetries"]] == [True, False, False]
    native = doc["symmetries"][1]["native"]
    assert native["target_reached"] is True
    assert native["min_range"] == min(x for x in native["min_range_by_start"])


def test_cli_can_assume_the_higher_symmetry(tmp_path):
    out = tmp_path / "geometry.json"
    args = ["geometry", str(RHOMBOHEDRAL), "--d-min", "3", "--assume", "metric-lowest"]
    assert main([*args, "--json", str(out)]) == 0
    assert json.loads(out.read_text())["assumed"] == "metric-lowest"
