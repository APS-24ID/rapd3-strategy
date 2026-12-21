"""Stage 3: dose and the plan.

The insulin sweep ins10_1 (Winter, Aragão & Bertram 2023, Zenodo, doi:10.5281/zenodo.8376818)
was recorded at 1 MGy for its 360°, with the beam matched to the crystal: 3600 images of
0.1° and 0.0026 s at full transmission, at 13.0 keV. The record gives no flux or sizes, so
the check runs the chain backwards: the flux that makes the recorded collection 1 MGy must
give back the recorded photons per degree, and the merged statistics the sweep recorded."""

import json

import numpy as np
import pytest
from test_resolution import EXPT, TRUTH, _snapshot, write_refl

from rapd3_strategy.cli import main
from rapd3_strategy.dose import (
    Beam,
    Composition,
    Crystal,
    DoseLimits,
    dose_rate,
    fluence_rate,
    gray_per_fluence,
    mass_absorption,
)
from rapd3_strategy.model import read_experiments
from rapd3_strategy.plan import Fixed, Hardware, PlanSettings, plan
from rapd3_strategy.raddose import Raddose3d
from rapd3_strategy.raddose import run as run_raddose

WATER = {"H": 0.111894, "O": 0.888106}
# NIST (Hubbell & Seltzer, X-Ray Mass Attenuation Coefficients), water, mu_en/rho, cm²/g.
NIST_WATER = {10.0: 4.944, 15.0: 1.374, 20.0: 0.5503}

INSULIN_KEV = 12.99981595525  # the sweep's photon energy, from its metadata
INSULIN_SECONDS = 3600 * 0.0026  # exposure of the whole sweep at full transmission
SIZE = (50.0, 50.0, 50.0)  # µm: any size will do, as the beam matches the crystal


@pytest.fixture(scope="module")
def models():
    return read_experiments(EXPT)


def test_water_absorption_against_nist():
    """Photoelectric absorption alone: within 6% of NIST's energy absorption, the rest
    mostly Compton scattering, which the analytic dose leaves out."""
    for kev, nist in NIST_WATER.items():
        assert mass_absorption(WATER, kev) == pytest.approx(nist, rel=0.06)
        assert mass_absorption(WATER, kev) < nist


def test_photons_per_gray_near_holtons_rule():
    """Holton (2009): about 2000 photons/µm² give 1 Gy at 12.4 keV in a protein crystal."""
    thin = Crystal((50.0, 50.0, 0.001))
    photons = 1.0 / gray_per_fluence(12.398, thin)
    assert 2000 < photons < 2700


def test_fluence_of_beam_profiles():
    crystal = Crystal(SIZE)
    assert fluence_rate(Beam(1e12, (50, 50)), crystal) == pytest.approx(1e12 / 2500)
    # A Gaussian beam matched to the crystal puts erf(sqrt(ln 2))² of its flux on it.
    g = fluence_rate(Beam(1e12, (50, 50), "gaussian"), crystal)
    assert g == pytest.approx(0.7610**2 * 1e12 / 2500, rel=1e-3)
    # A crystal larger than the beam: the dose is in the irradiated part.
    assert fluence_rate(Beam(1e12, (20, 20)), Crystal((100, 100, 50))) == pytest.approx(1e12 / 400)


def test_dose_scales_and_attenuates():
    beam = Beam(1e12, (50, 50))
    assert dose_rate(Beam(2e12, (50, 50)), Crystal(SIZE), 13.0) == pytest.approx(
        2 * dose_rate(beam, Crystal(SIZE), 13.0)
    )
    thick = dose_rate(beam, Crystal((50, 50, 500)), 13.0)
    assert thick < dose_rate(beam, Crystal(SIZE), 13.0)
    # Water, mostly oxygen by mass, absorbs more per gram than carbon-rich protein.
    wet = Crystal(SIZE, Composition(0.8))
    assert dose_rate(beam, wet, 13.0) > dose_rate(beam, Crystal(SIZE), 13.0)


def test_dose_limits():
    lim = DoseLimits()
    assert lim.limit(1.5, "native", "100K") == (15.0, "10 MGy per Å")
    assert lim.limit(4.0, "native", "100K") == (30.0, "30 MGy")
    assert lim.limit(1.5, "anomalous", "100K") == (5.0, "anomalous")
    assert lim.limit(0.4, "anomalous", "100K") == (4.0, "10 MGy per Å")
    assert lim.limit(1.5, "native", "room") == (0.2, "room temperature")
    assert DoseLimits(override=2.0).limit(1.5, "anomalous", "room") == (2.0, "given")


def _insulin_flux() -> float:
    """The flux that gives the recorded sweep 1 MGy, with the beam matched to the crystal."""
    per_second = 1e6 / INSULIN_SECONDS  # Gy/s
    fluence = per_second / gray_per_fluence(INSULIN_KEV, Crystal(SIZE))
    return fluence * SIZE[0] * SIZE[1]


def _settings(**kw) -> PlanSettings:
    base = dict(
        flux=_insulin_flux(),
        beam_um=SIZE[:2],
        crystal_um=SIZE,
        snapshot_exposure=0.0026,
        snapshot_transmission=1.0,
        dose_model="analytic",
    )
    return PlanSettings(**{**base, **kw})


def test_insulin_one_mgy_gives_back_the_recorded_sweep(models):
    """At the recorded sweep's dose, 1 MGy over a full turn, the plan must deliver the
    snapshot's photons per degree (the snapshot is part of that sweep), and predict the
    merged statistics the sweep recorded."""
    flux = _insulin_flux()
    rate = dose_rate(Beam(flux, SIZE[:2]), Crystal(SIZE), INSULIN_KEV)
    assert rate * INSULIN_SECONDS == pytest.approx(1e6)
    ps = _settings(limits=DoseLimits(override=1.0), b_per_mgy=0.0, d_tolerance=0.0)
    result = plan(models, _snapshot("dials"), ps)
    p = result.plans["anomalous"]
    assert p.range == pytest.approx(360.0)
    assert p.dose.value == pytest.approx(1.0, rel=1e-6)
    assert p.photons_per_degree == pytest.approx(1.0, rel=1e-6)
    # Transmission-seconds per degree as recorded: 0.0026 s per 0.1°.
    assert p.transmission * p.exposure / p.oscillation == pytest.approx(0.026, rel=1e-6)
    assert p.cc_half_limit == pytest.approx(TRUTH["cc_half_limit"], abs=0.15)
    assert p.cc_half_limit >= TRUTH["cc_half_limit"]  # summation: conservative
    # The dose is the budget: the native plan's narrower range reaches as far on 1 MGy.
    n = result.plans["native"]
    assert n.range < 60.0 and n.dose.value == pytest.approx(1.0, rel=1e-6)
    assert n.cc_half_limit == pytest.approx(p.cc_half_limit, abs=0.05)
    assert n.multiplicity >= 3.5 and n.completeness > 0.99


def test_plans_keep_within_limits(models):
    """Whatever the flux, no plan exceeds its dose limit or the hardware's limits."""
    hw = Hardware(min_exposure=0.004, max_speed=20.0, min_transmission=0.01)
    results = {}
    for flux in (_insulin_flux() / 1000, _insulin_flux() * 100):
        results[flux] = plan(models, _snapshot("mxi"), _settings(flux=flux, hardware=hw))
        for p in results[flux].plans.values():
            assert p.dose.value <= p.dose_limit * (1 + 1e-9)
            assert hw.min_transmission <= p.transmission <= 1.0
            assert p.exposure >= hw.min_exposure - 1e-12
            assert p.oscillation / p.exposure <= hw.max_speed + 1e-9
            assert p.oscillation >= hw.min_oscillation
            assert hw.distance_limits[0] <= p.distance <= hw.distance_limits[1]
            assert p.time <= hw.max_time * (1 + 1e-9)
    weak = results[_insulin_flux() / 1000]
    assert "full transmission" in weak.plans["native"].limited_by


# The collection-time limit.


def test_weak_beam_is_held_to_the_time_limit(models):
    """Without a limit, a beam 1000 times weaker plans an hour; with the default 300 s
    it stays within it, at full transmission, on less dose."""
    weak = _insulin_flux() / 1000
    free = plan(models, _snapshot("dials"), _settings(flux=weak, hardware=Hardware(max_time=None)))
    held = plan(models, _snapshot("dials"), _settings(flux=weak))
    assert free.plans["anomalous"].time > 3000
    for mode, p in held.plans.items():
        assert p.time <= 300.0 * (1 + 1e-9)
        assert p.transmission == 1.0
        assert p.dose.value < free.plans[mode].dose.value
        assert any("time limit allows" in n for n in p.notes)


def test_too_many_images_are_widened_to_fit_the_time(models):
    """9000 images of 0.04 degrees at the fastest frames take 18 s: to fit 10 s, wider."""
    result = plan(models, _snapshot("dials"), _settings(hardware=Hardware(max_time=10.0)))
    p = result.plans["anomalous"]
    assert p.time <= 10.0 * (1 + 1e-9) and p.oscillation > 0.04
    assert any("keep within the time limit" in n for n in p.notes)
    assert not p.warnings


def test_fixed_exposure_over_the_time_limit_warns(models):
    fixed = Fixed(exposure=0.05, oscillation=0.1)
    hw = Hardware(max_time=60.0)
    result = plan(models, _snapshot("dials"), _settings(fixed=fixed, hardware=hw))
    p = result.plans["anomalous"]
    assert p.exposure == 0.05 and p.time == pytest.approx(180.0)
    assert any("over the collection-time limit" in w and "fixed exposure" in w for w in p.warnings)


def test_no_flux_is_held_to_the_time_limit(models):
    ps = PlanSettings(
        snapshot_exposure=0.0026, dose_model="analytic", hardware=Hardware(max_time=5.0)
    )
    result = plan(models, _snapshot("dials"), ps)
    p = result.plans["anomalous"]
    assert p.time <= 5.0 * (1 + 1e-9)
    assert "collection time" in p.limited_by and p.photons_per_degree < 1.0


def test_no_flux_keeps_the_snapshots_photons(models):
    result = plan(
        models, _snapshot("dials"), PlanSettings(snapshot_exposure=0.0026, dose_model="analytic")
    )
    for p in result.plans.values():
        assert p.dose is None and p.photons_per_degree == 1.0
    assert any("no flux" in w for w in result.warnings)


def test_room_temperature_and_aim(models):
    room = plan(models, _snapshot("dials"), _settings(temperature="room"))
    for p in room.plans.values():
        assert p.dose_limit == 0.2 and p.dose.value <= 0.2
    aimed = plan(models, _snapshot("dials"), _settings(aim=1.5))
    p = aimed.plans["native"]
    assert "aimed resolution" in p.limited_by
    assert p.cc_half_limit <= 1.5


def test_cli(tmp_path, capsys):
    refl = tmp_path / "integrated.refl"
    write_refl(refl, _snapshot("dials"))
    out = tmp_path / "plan.json"
    args = ["plan", str(EXPT), str(refl), "--snapshot-exposure", "0.0026"]
    args += ["--flux", f"{_insulin_flux():.6g}", "--beam", "50", "50", "--json", str(out)]
    args += ["--dose-model", "analytic", "--oscillation", "0.1"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "Native plan" in text and "PLACEHOLDER" in text
    assert "0.1° per image (fixed)" in text
    doc = json.loads(out.read_text())
    assert doc["schema"] == "rapd3-strategy/plan/1"
    assert doc["dose"]["source"] == "analytic"
    assert "distance_limits" in doc["hardware"]["placeholders"]
    assert "max_time" in doc["hardware"]["placeholders"]
    assert doc["hardware"]["max_time"] == 300.0
    native = doc["plans"]["native"]
    assert np.isfinite(native["dose"]["mgy"]) and native["dose"]["source"] == "analytic"
    assert doc["fixed"] == {"oscillation": 0.1} and native["fixed"] == ["oscillation"]
    assert native["oscillation"] == 0.1
    # A fixed set that can't hold together is refused, with the reason.
    bad = args + ["--range", "0.05"]
    assert main(bad) == 2
    assert "wider than the fixed range" in capsys.readouterr().err


# Fixed choices.


def test_fixed_oscillation_keeps_the_dose_within_the_limit(models):
    result = plan(models, _snapshot("dials"), _settings(fixed=Fixed(oscillation=0.1)))
    for p in result.plans.values():
        assert p.oscillation == 0.1 and p.fixed == ["oscillation"]
        assert p.dose.value <= p.dose_limit
        assert p.transmission * p.exposure / 0.1 > 0
        assert not p.warnings


@pytest.fixture(scope="module")
def costly(models):
    """Wide images, a long distance and a short range: each costs something."""
    fixed = Fixed(oscillation=1.0, distance=250.0, range=20.0)
    return plan(models, _snapshot("dials"), _settings(fixed=fixed))


def test_fixed_choices_are_kept_and_their_costs_named(costly):
    p = costly.plans["native"]
    assert (p.oscillation, p.distance, p.range) == (1.0, 250.0, 20.0)
    text = " ".join(p.warnings)
    assert "spots overlap in rotation" in text
    assert "resolution lost off the detector" in text
    assert "incomplete" in text
    assert sorted(p.fixed) == ["distance", "oscillation", "range"]


def test_fixed_photons_over_the_limit_warn(models):
    """The recorded insulin collection, fixed, at room temperature: over its limit."""
    fixed = Fixed(oscillation=0.1, range=360.0, exposure=0.0026, transmission=1.0)
    result = plan(models, _snapshot("dials"), _settings(fixed=fixed, temperature="room"))
    p = result.plans["native"]
    assert p.dose.value == pytest.approx(1.0, rel=1e-6)
    assert p.exposure == 0.0026 and p.transmission == 1.0
    assert any("dose over the limit" in w for w in p.warnings)
    assert "fixed exposure and transmission" in p.limited_by


def test_fixed_values_outside_the_hardware_warn(models):
    fixed = Fixed(exposure=0.001, oscillation=0.2)
    result = plan(models, _snapshot("dials"), _settings(fixed=fixed))
    text = " ".join(result.plans["native"].warnings)
    assert "shorter than the hardware's" in text and "faster than its" in text


@pytest.mark.parametrize(
    "fixed, reason",
    [
        (Fixed(oscillation=2.0, range=1.0), "wider than the fixed range"),
        (Fixed(transmission=1.5), "at most 1"),
        (Fixed(range=400.0), "more than a full turn"),
        (Fixed(exposure=0.0), "above 0"),
    ],
)
def test_impossible_fixed_sets_are_refused(models, fixed, reason):
    with pytest.raises(ValueError, match=reason):
        plan(models, _snapshot("dials"), _settings(fixed=fixed))


# RADDOSE-3D: only where it can run (CI has no Java).

RD = Raddose3d()
needs_raddose = pytest.mark.skipif(
    isinstance(RD.locate(), str), reason="RADDOSE-3D not available (set RADDOSE3D_JAR)"
)
CELL = (78.07, 78.07, 78.07, 90.0, 90.0, 90.0)


@needs_raddose
@pytest.mark.parametrize(
    "beam, crystal",
    [
        (Beam(1e12, (50, 50)), Crystal((50, 50, 50))),  # matched, top hat
        (Beam(1e12, (50, 50), "gaussian"), Crystal((50, 50, 50))),  # matched, Gaussian
        (Beam(1e12, (100, 100)), Crystal((30, 30, 30))),  # crystal smaller than the beam
        (Beam(1e12, (100, 100), "gaussian"), Crystal((30, 30, 30))),
        (Beam(1e12, (20, 20)), Crystal((100, 100, 50))),  # larger than the beam, top hat
        (Beam(1e12, (50, 50)), Crystal((50, 200, 200))),  # thick
    ],
)
def test_raddose_agrees_with_the_closed_form_without_rotation(beam, crystal):
    r = run_raddose(RD, beam, crystal, 12.4, CELL, 0.0)
    assert r.last_dwd == pytest.approx(dose_rate(beam, crystal, 12.4), rel=0.06)


@needs_raddose
def test_raddose_rotation_spreads_the_dose_of_a_large_crystal():
    """Turning a crystal larger than the beam brings new volume in: the closed form, which
    ignores that, overestimates."""
    beam, crystal = Beam(1e12, (20, 20)), Crystal((100, 100, 50))
    turned = run_raddose(RD, beam, crystal, 12.4, CELL, 90.0)
    assert turned.last_dwd < 0.6 * dose_rate(beam, crystal, 12.4)
    assert turned.max > 0.9 * dose_rate(beam, crystal, 12.4)


@needs_raddose
def test_raddose_repeats_with_its_seed():
    beam, crystal = Beam(1e12, (20, 20), "gaussian"), Crystal((60, 60, 40))
    a = run_raddose(RD, beam, crystal, 12.4, CELL, 30.0)
    b = run_raddose(RD, beam, crystal, 12.4, CELL, 30.0)
    assert a == b


@needs_raddose
def test_insulin_with_raddose(models):
    """The recorded collection, fixed, through RADDOSE-3D: about 0.92 MGy where the closed
    form, calibrated to 1 MGy, gives 1."""
    fixed = Fixed(oscillation=0.1, range=360.0, exposure=0.0026, transmission=1.0)
    result = plan(models, _snapshot("dials"), _settings(fixed=fixed, dose_model="raddose3d"))
    assert result.dose_source == "raddose3d"
    d = result.plans["anomalous"].dose
    assert d.source == "raddose3d" and d.analytic == pytest.approx(1.0, rel=1e-6)
    assert 0.85 < d.value < 0.98
    assert d.average_dwd < d.value < d.max


def test_dose_falls_back_without_raddose(models, tmp_path):
    missing = Raddose3d(jar=str(tmp_path / "none.jar"))
    result = plan(models, _snapshot("dials"), _settings(dose_model="auto", raddose3d=missing))
    assert result.dose_source == "analytic"
    assert result.plans["native"].dose.source == "analytic"
    assert any("closed form" in w for w in result.warnings)
    with pytest.raises(ValueError, match="RADDOSE-3D was asked for"):
        plan(models, _snapshot("dials"), _settings(dose_model="raddose3d", raddose3d=missing))
