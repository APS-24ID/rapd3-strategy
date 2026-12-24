"""The insulin example: cubic I2(1)3, a = 78 Å, on an EIGER2 16M at Diamond beamline I04.

Data: Winter, Aragão & Bertram (2023), Zenodo, doi:10.5281/zenodo.8376818 (CC BY 4.0);
see tests/fixtures/README.md.

``insulin_cI.expt`` and ``insulin_hR.expt`` are DIALS's models from two 1-degree wedges 90
degrees apart, in the cubic setting and in the rhombohedral one DIALS recommended from so
little data. ``insulin_observed_2A.json`` is what the full 360-degree run of the same
crystal recorded (made by ``scripts/observed_completeness.py`` from its unmerged data):
the truth the predictions are tested against.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rapd3_strategy.cli import main
from rapd3_strategy.completeness import evaluate
from rapd3_strategy.detector import module_fraction
from rapd3_strategy.geometry import Settings, geometry
from rapd3_strategy.model import read_experiments, read_expt
from rapd3_strategy.predict import (
    Recording,
    detector_resolution,
    lattice_points,
    observations,
    rotation_angles,
)
from rapd3_strategy.symmetry import lattice_of

FIXTURES = Path(__file__).parent / "fixtures"
CUBIC = FIXTURES / "insulin_cI.expt"
RHOMBOHEDRAL = FIXTURES / "insulin_hR.expt"
OBSERVED = json.loads((FIXTURES / "insulin_observed_2A.json").read_text())


def test_reads_the_snapshot():
    m = read_expt(CUBIC)
    assert m.space_group == "I 2 3"
    assert m.cell[0] == pytest.approx(78.0, abs=0.1)
    assert m.wavelength == pytest.approx(0.9537, abs=1e-4)
    assert m.axis == pytest.approx([1.0, 0.0, 0.0], abs=0.01)
    assert (m.scan_start, m.scan_width) == pytest.approx((0.0, 1.0))
    assert m.sigma_m == pytest.approx(0.0885, abs=1e-4)
    assert m.distance == pytest.approx(170.26, abs=0.01)
    assert [w.scan_start for w in read_experiments(CUBIC)] == pytest.approx([0.0, 90.0])
    assert read_expt(RHOMBOHEDRAL).space_group == "R 3:H"


def test_a_wedge_of_one_image_keeps_its_width(tmp_path):
    """dxtbx writes one angle for a scan of one image, and the image's width beside it."""
    doc = json.loads(CUBIC.read_text())
    for scan, start in zip(doc["scan"], (290.0, 380.0), strict=True):
        scan["image_range"] = [1, 1]
        scan["properties"] = {"oscillation": [start], "oscillation_width": [1.0]}
    path = tmp_path / "one_image.expt"
    path.write_text(json.dumps(doc))
    wedges = read_experiments(path)
    assert [(w.scan_start, w.scan_width, w.scan_step) for w in wedges] == [
        (290.0, 1.0, 1.0),
        (380.0, 1.0, 1.0),
    ]


def test_eiger_16m_modules():
    panel = read_expt(CUBIC).panels[0]
    assert module_fraction(panel) == pytest.approx(0.931, abs=0.001)


def test_moving_the_detector():
    m = read_expt(CUBIC)
    far = m.with_distance(300.0)
    assert far.distance == pytest.approx(300.0)
    assert detector_resolution(far)[0] > detector_resolution(m)[0] + 0.5


def test_predictions_match_dials():
    """DIALS predicted 1,017,951 reflections to 1.2 Å in a full turn on this detector,
    which reaches 1.35 Å at its nearest edge; the fixture keeps the count and 400 of
    them with their angles. DIALS's predictions know nothing of module gaps."""
    ref = json.loads((FIXTURES / "insulin_cI_dials_predictions.json").read_text())
    m = read_expt(CUBIC)
    lattice = lattice_of(m)
    hkl, _ = lattice_points(lattice, ref["d_min"], margin=0.0)
    rec = Recording(gaps=False, min_zeta=0.0)
    assert len(observations(m, lattice, hkl, rec).phi) == ref["n_predicted"]
    sample = np.array(ref["sample"])
    angles = rotation_angles(m, lattice, lattice.to_primitive_hkl(sample[:, :3]))
    diff = np.abs((angles - sample[:, 3:4] + 180.0) % 360.0 - 180.0).min(axis=1)
    assert diff.max() < 1e-3


@pytest.fixture(scope="module")
def cubic():
    return geometry(read_experiments(CUBIC), Settings(d_min=2.0))


@pytest.fixture(scope="module")
def rhombohedral():
    return geometry(read_experiments(RHOMBOHEDRAL), Settings(d_min=2.0))


def _by_point_group(result):
    return {r.candidate.point_group: r for r in result.results}


def test_against_the_full_run():
    """The truth is built from each observation's centroid, so partiality at the ends of a
    range is left out of the prediction too (least_measured 0.5)."""
    rec = Recording(least_measured=0.5)
    r = geometry(read_expt(CUBIC), Settings(d_min=2.0, recording=rec)).role("indexed")
    assert r.candidate.point_group == "23"
    for mode in ("native", "anomalous"):
        s = r.sweep(mode)
        observed = np.array([x[mode] for x in OBSERVED["min_range"]])
        predicted = np.array([s.min_range[s.index_of(x["start"])] for x in OBSERVED["min_range"]])
        diff = predicted - observed
        # The range for 99%, from 36 starts: right on average, within 1 degree typically.
        assert abs(diff.mean()) < 0.5
        assert np.sqrt((diff**2).mean()) < 1.5
        assert np.abs(diff).max() < 5.0
        assert abs(predicted.min() - observed.min()) < 1.0
        windows = OBSERVED["windows"]
        c = np.array([s.at(s.index_of(w["start"]), w["range"]) - w[mode] for w in windows])
        assert abs(c.mean()) < 0.005
        wide = np.array([w["range"] >= 20 for w in windows])
        assert np.abs(c[wide]).max() < 0.02


def test_cubic_setting(cubic):
    groups = _by_point_group(cubic)
    assert list(groups) == ["23", "432"]
    assert groups["23"].candidate.roles == ("indexed", "metric-lowest")
    native = groups["23"].native
    assert native.max_completeness > 0.995
    # Far less than 90 degrees: about 26 for 99% native, 37 anomalous.
    assert 20 < native.min_range.min() < 32
    assert 30 < groups["23"].anomalous.min_range.min() < 45
    rec = cubic.recommendations["native"]
    assert rec.range_for.candidate.point_group == "23"
    assert rec.confidence == "medium"
    assert rec.range == pytest.approx(native.min_range.min(), abs=0.01)
    assert rec.at["native"] >= 0.99


def test_wedges_that_disagree_are_flagged(cubic):
    assert cubic.wedges.layout == "separated"
    assert cubic.wedges.spread > 1.0
    assert "first wedge" in cubic.wedges.used
    assert any("refine them together" in w for w in cubic.warnings)


def test_rhombohedral_setting_plans_safe_range_from_a_cubic_start(rhombohedral, cubic):
    groups = _by_point_group(rhombohedral)
    assert list(groups) == ["3", "23", "432"]
    assert groups["3"].units.sampled
    assert groups["23"].candidate.roles == ("metric-lowest",)
    for pg in ("23", "432"):
        a, b = groups[pg].native, _by_point_group(cubic)[pg].native
        assert a.n_unique == b.n_unique
        assert a.min_range.min() == pytest.approx(b.min_range.min(), abs=1.0)
    rec = rhombohedral.recommendations["native"]
    assert rec.range_for.candidate.point_group == "3"
    assert rec.start_for.candidate.point_group == "23"
    # From the start chosen, the cubic data are complete nearly as soon as they can be,
    # and the R3 range is the shortest such a start allows.
    best23 = groups["23"].native.min_range.min()
    assert rec.complete_at["23"] <= max(best23 + 2.0, 1.1 * best23) + 1e-6
    assert rec.range >= groups["3"].native.min_range.min()
    assert rec.range == pytest.approx(rec.complete_at["3"])


def test_policies():
    models = read_experiments(RHOMBOHEDRAL)
    likely = geometry(models, Settings(d_min=2.5, policy="likely"))
    assert likely.recommendations["native"].range_for.candidate.point_group == "23"
    given = geometry(models, Settings(d_min=2.5, policy="given", space_group="I 21 3"))
    rec = given.recommendations["native"]
    assert rec.range_for.candidate.point_group == "23"
    assert rec.confidence == "high"
    with pytest.raises(ValueError):
        geometry(models, Settings(d_min=2.5, policy="given"))
    with pytest.raises(ValueError):
        geometry(models, Settings(d_min=2.5, space_group="P 43 21 2"))


def test_one_wedge_plans_for_p1():
    result = geometry(read_expt(RHOMBOHEDRAL), Settings(d_min=2.5))
    assert result.wedges.layout == "single"
    rec = result.recommendations["native"]
    assert rec.confidence == "low"
    assert rec.range_for.candidate.point_group == "1"
    assert rec.range > 140
    assert any("P1" in w for w in result.warnings)


def test_sampling_agrees_with_enumeration():
    m = read_expt(RHOMBOHEDRAL)
    rec = Recording()
    exact = geometry(m, Settings(d_min=2.0, policy="likely", max_units=100_000)).role("indexed")
    sampled = geometry(m, Settings(d_min=2.0, policy="likely", recording=rec)).role("indexed")
    assert not exact.units.sampled and sampled.units.sampled
    for mode in ("native", "anomalous"):
        e, s = exact.sweep(mode), sampled.sweep(mode)
        assert s.n_unique == pytest.approx(e.n_unique, rel=0.01)
        assert np.abs(e.curve - s.curve).max() < 0.02
        assert abs(e.min_range.min() - s.min_range.min()) < 3.0


def test_evaluate_counts_pairs_and_multiplicity(cubic):
    units = cubic.role("indexed").units
    short, full = evaluate(units, 0.0, 30.0), evaluate(units, 0.0, 360.0)
    assert short["anomalous_pairs"] <= short["anomalous"] <= 1.0
    assert full["multiplicity"] > 10 * short["multiplicity"] / 2
    assert full["native"] > 0.995
    assert len(short["shells"]) == 10
    assert short["shells"][0]["d_max"] > short["shells"][-1]["d_min"]


def test_cli_writes_json(tmp_path, capsys):
    out = tmp_path / "geometry.json"
    args = ["geometry", str(RHOMBOHEDRAL), "--d-min", "2.5", "--json", str(out)]
    assert main([*args, "--evaluate", "0", "30"]) == 0
    text = capsys.readouterr().out
    assert "Recommended, native" in text and "metric-lowest" in text
    doc = json.loads(out.read_text())
    assert doc["schema"] == "rapd3-strategy/geometry/1"
    assert doc["input"]["expt"] == "insulin_hR.expt"
    assert [s["point_group"] for s in doc["symmetries"]] == ["3", "23", "432"]
    rec = doc["recommendations"]["native"]
    assert rec["range_point_group"] == "3" and rec["start_point_group"] == "23"
    assert rec["at_recommendation"]["native"] >= 0.99
    assert {e["point_group"] for e in doc["evaluations"]} == {"3", "23", "432"}
    native = doc["symmetries"][1]["native"]
    assert native["min_range"] == min(x for x in native["min_range_by_start"])


def test_cli_rejects_a_space_group_that_does_not_fit(capsys):
    args = ["geometry", str(CUBIC), "--d-min", "3", "--space-group", "P 61 2 2"]
    assert main([*args, "--json", "/dev/null"]) == 2
    assert "cannot have" in capsys.readouterr().err
