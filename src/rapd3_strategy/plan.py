"""Stage 3: the plan. Oscillation, total rotation, the dose to spend, and the exposure and
transmission that deliver it.

In order (docs/plan.md, Stage 3):

1. Resolution and distance (stage 2), then the range at that distance (stage 1).
2. **Oscillation:** half the mosaicity (Mueller et al. 2012), no wider than keeps spots of
   neighbouring orders apart in rotation (Dauter 1999), no finer than the hardware allows.
3. **Range:** the symmetry's range for completeness plus a margin, widened to reach the
   multiplicity aim (native); a full turn for anomalous data.
4. **Dose:** photons per degree relative to the snapshot's, ``g``, set the merged signal
   (stage 2 predicts it); the flux, beam and crystal convert ``g`` to dose (``dose.py``).
   Damage raises B by ``b_per_mgy`` per MGy; the prediction uses the B at half the dose.
   The plan spends the least dose that gets within ``d_tolerance`` of the best resolution
   the dose limit allows, or that reaches an aimed resolution.
5. **Exposure and transmission:** the shortest exposure the hardware allows, attenuated to
   deliver the dose; full transmission and a longer exposure if that is not enough.
6. If the resolution moved, the distance and range are worked out again, once.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .completeness import evaluate
from .dose import Beam, Composition, Crystal, DoseLimits, dose_rate
from .geometry import Settings as GeometrySettings
from .geometry import geometry
from .model import Model
from .reflections_io import Reflections
from .resolution import ResolutionResult, choose_distance, crossing, predict, resolution
from .resolution import Settings as ResolutionSettings

SCHEMA = "rapd3-strategy/plan/1"
HC = 12.398419843  # keV Å
N_DOSES = 25  # doses tried, from the limit down by DOSE_SPAN
DOSE_SPAN = 256.0


@dataclass(frozen=True)
class Hardware:
    """What the beamline can do. Every default is a PLACEHOLDER until NE-CAT supplies its
    own values; the JSON and the printed plan say so."""

    distance_limits: tuple[float, float] = (100.0, 1000.0)  # mm
    min_exposure: float = 0.002  # s per image: the fastest frame rate
    max_speed: float = 90.0  # degrees per second the goniometer turns
    min_transmission: float = 0.001
    min_oscillation: float = 0.01  # degrees
    oscillation_step: float = 0.01  # oscillations are multiples of this
    placeholders: tuple[str, ...] = (
        "distance_limits",
        "min_exposure",
        "max_speed",
        "min_transmission",
        "min_oscillation",
    )


@dataclass(frozen=True)
class PlanSettings:
    # The beam and crystal, from the collection stream. Without flux no dose is computed.
    flux: float | None = None  # photons/s at the sample at full transmission
    beam_um: tuple[float, float] | None = None
    beam_profile: str = "tophat"
    crystal_um: tuple[float, float, float] | None = None  # default: matched to the beam
    energy_kev: float | None = None  # default: the snapshot's
    solvent_fraction: float = 0.5
    # How the snapshot was recorded.
    snapshot_exposure: float = 1.0  # s per image
    snapshot_transmission: float = 1.0
    # Dose.
    temperature: str = "100K"  # or "room"
    limits: DoseLimits = DoseLimits()
    b_per_mgy: float = 1.0  # Å² per MGy (Kmetko et al. 2006)
    d_tolerance: float = 0.02  # Å: dose that buys less than this is not spent
    aim: float | None = None  # Å: spend only the dose that reaches this
    # Range.
    multiplicity: float = 3.5  # native aim
    range_margin: float = 5.0  # degrees past the symmetry's range for completeness
    hardware: Hardware = Hardware()
    space_group: str | None = None
    policy: str = "safe"
    stage2: ResolutionSettings = field(default_factory=lambda: ResolutionSettings(probe=0.6))


@dataclass(frozen=True)
class Plan:
    mode: str
    start: float
    range: float
    oscillation: float
    images: int
    exposure: float  # s per image
    transmission: float
    time: float  # s
    photons_per_degree: float  # relative to the snapshot
    distance: float
    dose: float | None  # MGy, average over the irradiated volume
    dose_limit: float | None
    dose_limit_basis: str | None
    isigma_limit: float | None
    cc_half_limit: float | None
    multiplicity: float  # at the distance chosen, in the symmetry the range is planned for
    completeness: float
    anomalous_pairs: float
    symmetry: str
    limited_by: list[str]
    notes: list[str]


@dataclass(frozen=True)
class PlanResult:
    resolution: ResolutionResult
    plans: dict[str, Plan]
    dose_rate: float | None  # Gy/s at full transmission
    energy_kev: float
    settings: PlanSettings
    warnings: list[str]


def _round_step(x: float, step: float) -> float:
    return max(step, round(x / step) * step)


def _oscillation_cap(model: Model, d_min: float, hw: Hardware) -> float:
    """Dauter (1999): orders along the longest axis a are d/a radians apart in rotation,
    and each takes its rocking width (FWHM about 2.355 sigma_m)."""
    sigma_m = model.sigma_m or 0.1
    return float(np.degrees(d_min / max(model.cell[:3])) - 2.355 * sigma_m)


def oscillation(model: Model, d_min: float, hw: Hardware) -> tuple[float, list[str]]:
    """Half the mosaicity, capped so that spots of neighbouring orders along the longest
    axis are apart in rotation, floored by the hardware."""
    notes = []
    sigma_m = model.sigma_m or 0.1
    want = 0.5 * sigma_m
    cap = _oscillation_cap(model, d_min, hw)
    if cap > 0 and want > cap:
        want = cap
        notes.append("oscillation narrowed so spots don't overlap in rotation")
    if want < hw.min_oscillation:
        want = hw.min_oscillation
        notes.append("oscillation at the hardware's finest")
    return _round_step(want, hw.oscillation_step), notes


@dataclass(frozen=True)
class _Try:
    dose: float | None
    g: float
    isigma: float | None
    cc: float | None
    shells: object

    @property
    def d(self) -> float | None:
        return self.cc if self.cc is not None else self.isigma


def _predict(res: ResolutionResult, start, width, osc, g, b_extra) -> _Try:
    f = res.falloff
    sh = predict(res.units, f, res.noise, res.edges, start, width, osc, g, f.b + b_extra)
    s = res.settings
    return _Try(None, g, crossing(sh, sh.isigma, s.isigma), crossing(sh, sh.cc_half, s.cc_half), sh)


def _choose_dose(res, start, width, osc, per_g, limit, ps: PlanSettings, d_floor):
    """Try doses up to ``limit`` (MGy); ``per_g`` is MGy at g = 1 over the range.
    Returns the chosen try, why it was chosen, and notes."""
    tries = []
    for dose in limit * np.geomspace(1.0 / DOSE_SPAN, 1.0, N_DOSES):
        t = _predict(res, start, width, osc, dose / per_g, ps.b_per_mgy * dose / 2.0)
        tries.append(replace(t, dose=float(dose)))
    ds = np.array([t.d if t.d is not None else d_floor for t in tries])
    notes = []
    if ps.aim is not None:
        ok = np.nonzero(ds <= ps.aim)[0]
        if len(ok):
            return tries[ok[0]], "aimed resolution", notes
        notes.append(f"the aimed {ps.aim:.2f} Å is not reached within the dose limit")
    j = int(np.argmin(ds))
    i = int(np.nonzero(ds <= ds[j] + ps.d_tolerance)[0][0])
    if j < len(tries) - 1:
        notes.append(
            f"the best resolution, {ds[j]:.2f} Å, comes at {tries[j].dose:.2g} MGy: beyond "
            "that, damage costs more than the extra photons give"
        )
    if i == len(tries) - 1:
        return tries[i], "dose limit", notes
    if i == j:
        return tries[i], "radiation damage", notes
    return tries[i], f"diminishing returns (more dose gains under {ps.d_tolerance:g} Å)", notes


def plan(models: list[Model], refl: Reflections, settings: PlanSettings) -> PlanResult:
    ps = settings
    hw = ps.hardware
    model = models[0]
    warnings = []
    s2 = replace(ps.stage2, distance_limits=hw.distance_limits)
    res = resolution(model, refl, s2, ps.space_group)
    warnings.extend(res.warnings)
    if res.target is None:
        raise ValueError("no resolution limit within the prediction: nothing to plan to")
    energy = ps.energy_kev or HC / model.wavelength
    if abs(energy - HC / model.wavelength) > 0.01 * energy:
        warnings.append(
            "the energy differs from the snapshot's: the dose is for the energy given, the "
            "signal for the snapshot's"
        )
    rate = None
    if ps.flux is not None:
        if ps.beam_um is None:
            raise ValueError("a flux needs a beam size to give a dose")
        beam = Beam(ps.flux, ps.beam_um, ps.beam_profile)
        size = ps.crystal_um or (*ps.beam_um, float(np.mean(ps.beam_um)))
        if ps.crystal_um is None:
            warnings.append("no crystal size: taken as matched to the beam")
        rate = dose_rate(beam, Crystal(size, Composition(ps.solvent_fraction)), energy)
    else:
        warnings.append("no flux: no dose is computed, and the plan keeps the snapshot's photons")
    # Transmission-seconds per degree of the snapshot: g = 1 means as many photons per degree.
    snap_per_degree = ps.snapshot_transmission * ps.snapshot_exposure / model.scan_step
    spot_px = 2.0 * np.sqrt(res.noise.pixels_per_image[0] / np.pi)
    pixel = model.panels[0].pixel_mm[0] if model.panels[0].pixel_mm else 0.075
    d_floor = float(res.edges[-1])
    plans = {}
    for mode in ("native", "anomalous"):
        d = res.target
        for _ in range(2):  # once more if the dose moved the resolution
            choice = choose_distance(model, d, spot_px * pixel, s2)
            geo = geometry(
                models,
                GeometrySettings(
                    d_min=d,
                    distance=choice.distance,
                    space_group=ps.space_group,
                    policy=ps.policy,
                ),
            )
            rec = geo.recommendations[mode]
            osc, notes = oscillation(model, d, hw)
            limited = []
            start, width = rec.start, rec.range
            if not np.isfinite(width):
                width = 360.0
                notes.append("completeness target not reached in a full turn")
            width = min(360.0, width + ps.range_margin)
            if mode == "native":
                units = rec.range_for.units
                need = width
                for _ in range(3):  # multiplicity grows about linearly with range
                    mult = evaluate(units, start, need)["multiplicity"]
                    if mult >= ps.multiplicity or need >= 360.0:
                        break
                    need = min(360.0, need * ps.multiplicity / max(mult, 1e-9) + 0.5)
                if need > width:
                    width = need
                    limited.append("multiplicity aim")
                    if evaluate(units, start, width)["multiplicity"] < ps.multiplicity:
                        notes.append(
                            f"multiplicity {ps.multiplicity:g} is not reached in a full turn"
                        )
            else:
                width = 360.0
                limited.append("full turn for anomalous data")
            images = int(np.ceil(width / osc - 1e-9))
            width = images * osc
            if rate is None:
                t = _predict(res, start, width, osc, 1.0, 0.0)
                why, limit, basis = "no flux: the snapshot's photons per degree", None, None
                dose_notes = []
            else:
                per_g = rate * snap_per_degree * width / 1e6  # MGy at g = 1
                limit, basis = ps.limits.limit(d, mode, ps.temperature)
                for _ in range(3):
                    t, why, dose_notes = _choose_dose(
                        res, start, width, osc, per_g, limit, ps, d_floor
                    )
                    new_limit, new_basis = ps.limits.limit(t.d or d_floor, mode, ps.temperature)
                    if abs(new_limit - limit) < 0.01 * limit:
                        break
                    limit, basis = new_limit, new_basis
            limited.append(why)
            notes.extend(dose_notes)
            new_d = t.d if t.d is not None else d_floor
            if t.d is None:
                notes.append("the limit is beyond the prediction")
            if abs(new_d - d) < 0.02:
                break
            d = new_d
        # Exposure and transmission for the photons per degree chosen.
        per_degree = t.g * snap_per_degree  # transmission-seconds per degree
        exposure = max(hw.min_exposure, osc / hw.max_speed)
        trans = per_degree * osc / exposure
        if trans > 1.0:
            trans, exposure = 1.0, per_degree * osc
            limited.append("full transmission")
        elif trans < hw.min_transmission:
            # Too many photons even fully attenuated at the fastest frames: fewer per
            # degree by wider images, up to what keeps spots apart in rotation.
            cap = max(osc, _oscillation_cap(model, d, hw))
            wide = min(cap, hw.min_transmission * hw.min_exposure / per_degree)
            osc = max(osc, np.ceil(wide / hw.oscillation_step - 1e-9) * hw.oscillation_step)
            exposure = max(hw.min_exposure, osc / hw.max_speed)
            trans = max(hw.min_transmission, min(1.0, per_degree * osc / exposure))
            images = int(np.ceil(width / osc - 1e-9))
            width = images * osc
            notes.append(f"attenuation at its strongest: images widened to {osc:g}°")
            if trans * exposure / osc > per_degree * 1.001:
                notes.append("more photons than chosen: the beam can't be attenuated enough")
        g = trans * exposure / osc / snap_per_degree
        if abs(g - t.g) > 1e-3 * t.g:
            dose_g = (
                ps.b_per_mgy * (rate * g * snap_per_degree * width / 1e6) / 2.0 if rate else 0.0
            )
            t = _predict(res, start, width, osc, g, dose_g)
        dose = rate * trans * exposure * images / 1e6 if rate is not None else None
        if dose is not None and limit is not None and dose > limit * (1 + 1e-9):
            warnings.append(
                f"{mode} plan: the beam can't be attenuated enough to keep within "
                f"{limit:.3g} MGy ({dose:.3g} MGy): lower the flux"
            )
        ev = evaluate(rec.range_for.units, start, width)
        plans[mode] = Plan(
            mode=mode,
            start=float(start),
            range=float(width),
            oscillation=float(osc),
            images=images,
            exposure=float(exposure),
            transmission=float(trans),
            time=float(exposure * images),
            photons_per_degree=float(g),
            distance=float(choice.distance),
            dose=dose,
            dose_limit=limit,
            dose_limit_basis=basis,
            isigma_limit=t.isigma,
            cc_half_limit=t.cc,
            multiplicity=ev["multiplicity"],
            completeness=ev["native"],
            anomalous_pairs=ev["anomalous_pairs"],
            symmetry=rec.range_for.candidate.point_group,
            limited_by=limited,
            notes=notes + choice.notes,
        )
    return PlanResult(res, plans, rate, energy, ps, warnings)


def to_json(result: PlanResult, inputs: dict | None = None) -> dict:
    ps = result.settings
    hw = ps.hardware
    return {
        "schema": SCHEMA,
        "input": inputs or {},
        "beam": {
            "flux": ps.flux,
            "size_um": ps.beam_um,
            "profile": ps.beam_profile,
            "energy_kev": result.energy_kev,
        },
        "crystal_um": ps.crystal_um,
        "dose": {
            "source": "analytic" if result.dose_rate is not None else None,
            "rate_gy_per_s": result.dose_rate,
            "temperature": ps.temperature,
            "b_per_mgy": ps.b_per_mgy,
            "limits": {
                "native_cap": ps.limits.native_cap,
                "native_per_angstrom": ps.limits.native_per_angstrom,
                "anomalous": ps.limits.anomalous,
                "room_temperature": ps.limits.room_temperature,
                "override": ps.limits.override,
            },
        },
        "hardware": {
            "distance_limits": list(hw.distance_limits),
            "min_exposure": hw.min_exposure,
            "max_speed": hw.max_speed,
            "min_transmission": hw.min_transmission,
            "min_oscillation": hw.min_oscillation,
            "placeholders": list(hw.placeholders),
        },
        "falloff_b": result.resolution.falloff.b,
        "plans": {
            mode: {
                "start": p.start,
                "range": p.range,
                "oscillation": p.oscillation,
                "images": p.images,
                "exposure": p.exposure,
                "transmission": p.transmission,
                "time": p.time,
                "photons_per_degree": p.photons_per_degree,
                "distance": p.distance,
                "dose_mgy": p.dose,
                "dose_limit_mgy": p.dose_limit,
                "dose_limit_basis": p.dose_limit_basis,
                "isigma_limit": p.isigma_limit,
                "cc_half_limit": p.cc_half_limit,
                "multiplicity": p.multiplicity,
                "symmetry": p.symmetry,
                "completeness": p.completeness,
                "anomalous_pairs": p.anomalous_pairs,
                "limited_by": p.limited_by,
                "notes": p.notes,
            }
            for mode, p in result.plans.items()
        },
        "warnings": result.warnings,
    }
