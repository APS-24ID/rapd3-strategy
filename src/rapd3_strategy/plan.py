"""Stage 3: the plan. Oscillation, total rotation, the dose to spend, and the exposure and
transmission that deliver it.

In order (docs/plan.md, Stage 3):

1. Resolution and distance (stage 2), then the range at that distance (stage 1).
2. **Oscillation:** half the mosaicity (Mueller et al. 2012), no wider than keeps spots of
   neighbouring orders apart in rotation (Dauter 1999), no finer than the hardware allows.
3. **Range:** the symmetry's range for completeness plus a margin, widened to reach the
   multiplicity aim (native); a full turn for anomalous data.
4. **Dose:** photons per degree relative to the snapshot's, ``g``, set the merged signal
   (stage 2 predicts it); the flux, beam and crystal convert ``g`` to dose, by RADDOSE-3D
   when it is available (``raddose.py``), else by the closed form (``dose.py``).
   Damage raises B by ``b_per_mgy`` per MGy; the prediction uses the B at half the dose.
   The plan spends the least dose that gets within ``d_tolerance`` of the best resolution
   the dose limit allows, or that reaches an aimed resolution.
5. **Exposure and transmission:** the shortest exposure the hardware allows, attenuated to
   deliver the dose; full transmission and a longer exposure if that is not enough.
6. If the resolution moved, the distance and range are worked out again, once.

**Fixed choices.** Any of the oscillation, distance, start, range, exposure and
transmission can be fixed (``Fixed``, from the collection stream or the command line);
the rest is solved around them. A fixed value is used as given, even when it costs
something, and the plan warns of the cost: spots overlapping, resolution off the detector,
incomplete data, a dose over the limit, or a value outside the hardware's limits. Values
that cannot hold together (an oscillation wider than the range, a transmission above 1)
are refused with the reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np

from .completeness import evaluate
from .dose import Beam, Composition, Crystal, DoseLimits, dose_rate
from .geometry import Settings as GeometrySettings
from .geometry import geometry
from .model import Model
from .predict import detector_resolution
from .raddose import Raddose3d, RaddoseDose
from .raddose import run as run_raddose
from .reflections_io import Reflections
from .resolution import ResolutionResult, choose_distance, crossing, predict, resolution
from .resolution import Settings as ResolutionSettings

SCHEMA = "rapd3-strategy/plan/1"
HC = 12.398419843  # keV Å
N_DOSES = 25  # doses tried, from the limit down by DOSE_SPAN
DOSE_SPAN = 256.0
DOSE_MODELS = ("auto", "raddose3d", "analytic")


@dataclass(frozen=True)
class Hardware:
    """What the beamline can do. Every default is a PLACEHOLDER until NE-CAT supplies its
    own values; the JSON and the printed plan say so."""

    distance_limits: tuple[float, float] = (100.0, 1000.0)  # mm
    min_exposure: float = 0.002  # s per image: the fastest frame rate
    max_speed: float = 90.0  # degrees per second the goniometer turns
    min_transmission: float = 0.001
    min_oscillation: float = 0.01  # degrees
    max_time: float | None = 300.0  # s a plan may take; None for no limit
    oscillation_step: float = 0.01  # oscillations are multiples of this
    placeholders: tuple[str, ...] = (
        "distance_limits",
        "min_exposure",
        "max_speed",
        "min_transmission",
        "min_oscillation",
        "max_time",
    )


@dataclass(frozen=True)
class Fixed:
    """Choices the user has made; None leaves a choice to the plan. They apply to both the
    native and the anomalous plan."""

    oscillation: float | None = None  # degrees per image
    distance: float | None = None  # mm
    start: float | None = None  # degrees
    range: float | None = None  # degrees
    exposure: float | None = None  # s per image
    transmission: float | None = None  # 0 to 1

    def names(self) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name) is not None]

    def refuse(self) -> None:
        """Raise ValueError if the fixed values cannot hold together."""
        problems = []
        for name in ("oscillation", "distance", "range", "exposure", "transmission"):
            v = getattr(self, name)
            if v is not None and not v > 0:
                problems.append(f"the fixed {name} must be above 0, not {v:g}")
        if self.transmission is not None and self.transmission > 1.0:
            problems.append(f"the fixed transmission must be at most 1, not {self.transmission:g}")
        if self.range is not None and self.range > 360.0:
            problems.append(
                f"a fixed range of {self.range:g}° is more than a full turn, which is not "
                "planned yet"
            )
        if (
            self.oscillation is not None
            and self.range is not None
            and self.oscillation > self.range > 0
        ):
            problems.append(
                f"the fixed oscillation, {self.oscillation:g}°, is wider than the fixed range, "
                f"{self.range:g}°"
            )
        if problems:
            raise ValueError("the fixed choices can't be met: " + "; ".join(problems))


@dataclass(frozen=True)
class PlanSettings:
    # The beam and crystal, from the collection stream. Without flux no dose is computed.
    flux: float | None = None  # photons/s at the sample at full transmission
    beam_um: tuple[float, float] | None = None  # along the spindle, across it
    beam_profile: str = "tophat"
    crystal_um: tuple[float, float, float] | None = None  # spindle, across, beam; default
    energy_kev: float | None = None  # default: the snapshot's
    solvent_fraction: float = 0.5
    # How the snapshot was recorded.
    snapshot_exposure: float = 1.0  # s per image
    snapshot_transmission: float = 1.0
    # Dose.
    dose_model: str = "auto"  # RADDOSE-3D when it can run, else the closed form
    raddose3d: Raddose3d = Raddose3d()
    temperature: str = "100K"  # or "room"
    limits: DoseLimits = DoseLimits()
    b_per_mgy: float = 1.0  # Å² per MGy (Kmetko et al. 2006)
    d_tolerance: float = 0.02  # Å: dose that buys less than this is not spent
    aim: float | None = None  # Å: spend only the dose that reaches this
    # Range.
    multiplicity: float = 3.5  # native aim
    range_margin: float = 5.0  # degrees past the symmetry's range for completeness
    fixed: Fixed = Fixed()
    hardware: Hardware = Hardware()
    space_group: str | None = None
    policy: str = "safe"
    stage2: ResolutionSettings = field(default_factory=lambda: ResolutionSettings(probe=0.6))


@dataclass(frozen=True)
class Dose:
    """A plan's dose, MGy, and how it was computed."""

    value: float  # compared with the limit
    source: str  # "raddose3d" or "analytic"
    analytic: float  # the closed form's value, always, for comparison
    average_dwd: float | None = None  # RADDOSE-3D's, over the wedge
    max: float | None = None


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
    dose: Dose | None
    dose_limit: float | None
    dose_limit_basis: str | None
    isigma_limit: float | None
    cc_half_limit: float | None
    multiplicity: float  # at the distance chosen, in the symmetry the range is planned for
    completeness: float
    anomalous_pairs: float
    symmetry: str
    fixed: list[str]
    limited_by: list[str]
    notes: list[str]
    warnings: list[str]  # what fixed choices cost


@dataclass(frozen=True)
class PlanResult:
    resolution: ResolutionResult
    plans: dict[str, Plan]
    dose_rate: float | None  # Gy/s at full transmission, by the closed form
    dose_source: str | None  # what the plans' doses come from
    raddose3d_version: str | None
    energy_kev: float
    settings: PlanSettings
    warnings: list[str]


def _round_step(x: float, step: float) -> float:
    return max(step, round(x / step) * step)


def _oscillation_cap(model: Model, d_min: float) -> float:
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
    cap = _oscillation_cap(model, d_min)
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


def _deliver(per_degree, osc, cap, ps: PlanSettings):
    """Exposure and transmission that deliver ``per_degree`` transmission-seconds per
    degree, around any fixed exposure or transmission. Widens the images (when the
    oscillation is not fixed) if the beam is too strong even at the strongest attenuation
    and the shortest exposure. Returns (oscillation, exposure, transmission, limited_by,
    notes)."""
    fx, hw = ps.fixed, ps.hardware
    osc_free = fx.oscillation is None
    limited, notes = [], []

    def t_floor(o):
        return max(hw.min_exposure, o / hw.max_speed)

    def widen(at_least_t, at_least_trans):
        """The oscillation at which the floors give no more than per_degree."""
        nonlocal osc
        if not osc_free or per_degree <= 0:
            return
        wide = min(max(osc, cap), at_least_trans * at_least_t / per_degree)
        new = max(osc, np.ceil(wide / hw.oscillation_step - 1e-9) * hw.oscillation_step)
        if new > osc + 1e-9:
            osc = float(new)
            notes.append(f"images widened to {osc:g}° to take fewer photons per degree")

    if fx.exposure is not None and fx.transmission is not None:
        return osc, fx.exposure, fx.transmission, limited, notes
    if fx.exposure is not None:
        t = fx.exposure
        trans = per_degree * osc / t
        if trans > 1.0:
            limited.append("full transmission")
        elif trans < hw.min_transmission:
            widen(t, hw.min_transmission)
        trans = min(1.0, max(hw.min_transmission, per_degree * osc / t))
        return osc, t, trans, limited, notes
    if fx.transmission is not None:
        trans = fx.transmission
        if per_degree * osc / trans < t_floor(osc):
            widen(hw.min_exposure, trans)
        t = max(t_floor(osc), per_degree * osc / trans)
        return osc, t, trans, limited, notes
    t = t_floor(osc)
    trans = per_degree * osc / t
    if trans > 1.0:
        trans, t = 1.0, per_degree * osc
        limited.append("full transmission")
    elif trans < hw.min_transmission:
        widen(hw.min_exposure, hw.min_transmission)
        t = t_floor(osc)
        trans = max(hw.min_transmission, min(1.0, per_degree * osc / t))
    return osc, t, trans, limited, notes


def _hardware_warnings(fx: Fixed, osc: float, t: float, trans: float, hw: Hardware) -> list:
    out = []
    lo, hi = hw.distance_limits
    if fx.distance is not None and not lo <= fx.distance <= hi:
        out.append(f"the fixed distance, {fx.distance:g} mm, is outside {lo:g}-{hi:g} mm")
    if fx.oscillation is not None and fx.oscillation < hw.min_oscillation:
        out.append(
            f"the fixed oscillation, {fx.oscillation:g}°, is finer than the hardware's "
            f"{hw.min_oscillation:g}°"
        )
    if fx.exposure is not None and fx.exposure < hw.min_exposure:
        out.append(
            f"the fixed exposure, {fx.exposure:g} s, is shorter than the hardware's "
            f"{hw.min_exposure:g} s"
        )
    if fx.transmission is not None and fx.transmission < hw.min_transmission:
        out.append(
            f"the fixed transmission, {fx.transmission:g}, is below the hardware's "
            f"{hw.min_transmission:g}"
        )
    if osc / t > hw.max_speed * (1 + 1e-9) and (fx.exposure is not None):
        out.append(
            f"{osc:g}° in {t:g} s turns the goniometer at {osc / t:.0f}°/s, faster than its "
            f"{hw.max_speed:g}°/s"
        )
    return out


def _nearest_start(sweep, start: float) -> int:
    diff = np.abs((np.asarray(sweep.starts) - start + 180.0) % 360.0 - 180.0)
    return int(np.argmin(diff))


class _Rates:
    """Dose rates, Gy/s at full transmission, for a wedge: RADDOSE-3D's when it can run,
    the closed form's otherwise. Runs once per wedge width."""

    def __init__(self, ps: PlanSettings, beam, crystal, energy, cell, warnings):
        self.ps, self.beam, self.crystal, self.energy, self.cell = ps, beam, crystal, energy, cell
        self.analytic = dose_rate(beam, crystal, energy)
        self.cache: dict[float, RaddoseDose | None] = {}
        self.version = None
        self.warnings = warnings
        self.use_raddose = ps.dose_model in ("auto", "raddose3d")
        if ps.dose_model not in DOSE_MODELS:
            raise ValueError(f"dose model must be one of {DOSE_MODELS}")
        if self.use_raddose:
            where = ps.raddose3d.locate()
            if isinstance(where, str):
                if ps.dose_model == "raddose3d":
                    raise ValueError(f"RADDOSE-3D was asked for, but {where}")
                warnings.append(f"dose from the closed form: {where}")
                self.use_raddose = False

    def raddose(self, width: float) -> RaddoseDose | None:
        if not self.use_raddose:
            return None
        key = round(width, 1)
        if key not in self.cache:
            try:
                r = run_raddose(
                    self.ps.raddose3d, self.beam, self.crystal, self.energy, self.cell, key
                )
                self.version = r.version
            except RuntimeError as e:
                if self.ps.dose_model == "raddose3d":
                    raise ValueError(str(e)) from e
                self.warnings.append(f"dose from the closed form: {e}")
                self.use_raddose = False
                r = None
            self.cache[key] = r
        return self.cache[key]

    def rate(self, width: float) -> float:
        r = self.raddose(width)
        return r.last_dwd if r is not None else self.analytic

    def source(self) -> str:
        return "raddose3d" if self.use_raddose else "analytic"


def plan(models: list[Model], refl: Reflections, settings: PlanSettings) -> PlanResult:
    ps = settings
    hw, fx = ps.hardware, ps.fixed
    fx.refuse()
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
    rates = None
    if ps.flux is not None:
        if ps.beam_um is None:
            raise ValueError("a flux needs a beam size to give a dose")
        beam = Beam(ps.flux, ps.beam_um, ps.beam_profile)
        size = ps.crystal_um or (*ps.beam_um, float(np.mean(ps.beam_um)))
        if ps.crystal_um is None:
            warnings.append("no crystal size: taken as matched to the beam")
        crystal = Crystal(size, Composition(ps.solvent_fraction))
        rates = _Rates(ps, beam, crystal, energy, model.cell, warnings)
    else:
        warnings.append("no flux: no dose is computed, and the plan keeps the snapshot's photons")
    # Transmission-seconds per degree of the snapshot: g = 1 means as many photons per degree.
    snap_per_degree = ps.snapshot_transmission * ps.snapshot_exposure / model.scan_step
    spot_px = 2.0 * np.sqrt(res.noise.pixels_per_image[0] / np.pi)
    pixel = model.panels[0].pixel_mm[0] if model.panels[0].pixel_mm else 0.075
    spot_mm = spot_px * pixel
    d_floor = float(res.edges[-1])
    photons_fixed = fx.exposure is not None and fx.transmission is not None
    plans = {}
    for mode in ("native", "anomalous"):
        d = res.target
        for _ in range(2):  # once more if the dose moved the resolution
            notes, limited, costs = [], [], []
            if fx.distance is not None:
                dist = fx.distance
                dist_notes = []
            else:
                choice = choose_distance(model, d, spot_mm, s2)
                dist, dist_notes = choice.distance, choice.notes
            geo = geometry(
                models,
                GeometrySettings(
                    d_min=d, distance=dist, space_group=ps.space_group, policy=ps.policy
                ),
            )
            rec = geo.recommendations[mode]
            sweep = rec.range_for.sweep(mode)
            if fx.start is not None:
                start = float(fx.start) % 360.0
                base = float(sweep.min_range[_nearest_start(sweep, start)])
            else:
                start, base = rec.start, rec.range
            if fx.oscillation is not None:
                osc = float(fx.oscillation)
            else:
                osc, osc_notes = oscillation(model, d, hw)
                notes.extend(osc_notes)
            if fx.range is not None:
                width = float(fx.range)
            elif mode == "native":
                width = base
                if not np.isfinite(width):
                    width = 360.0
                    notes.append("completeness target not reached in a full turn")
                width = min(360.0, width + ps.range_margin)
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
            images = max(1, int(np.ceil(width / osc - 1e-6)))
            if fx.range is not None:
                images = max(1, int(round(width / osc)))
                if abs(images * osc - width) > 1e-6:
                    notes.append(f"range made a whole number of images: {images * osc:g}°")
            width = images * osc
            limit = basis = None
            dose_notes = []
            # The most photons per degree the time limit allows, at the highest
            # transmission allowed (with a fixed exposure, the time is fixed instead).
            g_time = None
            if hw.max_time is not None and fx.exposure is None:
                top = fx.transmission if fx.transmission is not None else 1.0
                g_time = top * hw.max_time / (snap_per_degree * width)
            if photons_fixed:
                g = fx.transmission * fx.exposure / osc / snap_per_degree
                b_extra = 0.0
                if rates is not None:
                    dose_now = rates.rate(width) * g * snap_per_degree * width / 1e6
                    b_extra = ps.b_per_mgy * dose_now / 2.0
                    limit, basis = ps.limits.limit(d, mode, ps.temperature)
                t = _predict(res, start, width, osc, g, b_extra)
                why = "fixed exposure and transmission"
            elif rates is None:
                g = 1.0
                why = "no flux: the snapshot's photons per degree"
                if g_time is not None and g_time < 1.0:
                    g, why = g_time, "collection time"
                t = _predict(res, start, width, osc, g, 0.0)
            else:
                per_g = rates.rate(width) * snap_per_degree * width / 1e6  # MGy at g = 1
                limit, basis = ps.limits.limit(d, mode, ps.temperature)
                for _ in range(3):
                    timed = g_time is not None and g_time * per_g < limit
                    spend = g_time * per_g if timed else limit
                    t, why, dose_notes = _choose_dose(
                        res, start, width, osc, per_g, spend, ps, d_floor
                    )
                    if timed and why == "dose limit":
                        why = "collection time"
                    if timed:
                        dose_notes.append(
                            f"the {hw.max_time:g} s time limit allows at most {spend:.2g} MGy, "
                            f"under the {limit:.3g} MGy dose limit"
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
            if abs(new_d - d) < 0.02 or (fx.distance is not None and fx.range is not None):
                break
            d = new_d
        # Exposure and transmission for the photons per degree chosen.
        per_degree = t.g * snap_per_degree  # transmission-seconds per degree
        osc_before = osc
        osc, exposure, trans, more_limited, more_notes = _deliver(
            per_degree, osc, _oscillation_cap(model, new_d), ps
        )
        limited.extend(more_limited)
        notes.extend(more_notes)
        if osc != osc_before:
            images = max(1, int(np.ceil(width / osc - 1e-6)))
            width = images * osc
        time_notes = []
        if (
            hw.max_time is not None
            and exposure * images > hw.max_time * (1 + 1e-6)
            and fx.exposure is None
            and fx.oscillation is None
        ):
            # Too many images even at the fastest frames: fewer, wider ones, as far as
            # keeps spots apart in rotation.
            want = width * hw.min_exposure / hw.max_time
            wide = min(max(osc, _oscillation_cap(model, new_d)), want)
            wide = max(osc, np.ceil(wide / hw.oscillation_step - 1e-9) * hw.oscillation_step)
            if wide > osc + 1e-9:
                osc, exposure, trans, more_limited, more_notes = _deliver(
                    per_degree, float(wide), _oscillation_cap(model, new_d), ps
                )
                images = max(1, int(np.ceil(width / osc - 1e-6)))
                width = images * osc
                limited.extend(x for x in more_limited if x not in limited)
                time_notes.append(f"images widened to {osc:g}° to keep within the time limit")
        notes.extend(time_notes)
        g = trans * exposure / osc / snap_per_degree
        dose = None
        if rates is not None:
            rate = rates.rate(width)
            value = rate * trans * exposure * images / 1e6
            rd = rates.raddose(width)
            analytic = rates.analytic * trans * exposure * images / 1e6
            dose = Dose(
                value=value,
                source=rates.source(),
                analytic=analytic,
                average_dwd=rd.dwd * trans * exposure * images / 1e6 if rd else None,
                max=rd.max * trans * exposure * images / 1e6 if rd else None,
            )
        if abs(g - t.g) > 1e-3 * t.g:
            b_extra = ps.b_per_mgy * dose.value / 2.0 if dose is not None else 0.0
            t = _predict(res, start, width, osc, g, b_extra)
        ev = evaluate(rec.range_for.units, start, width)
        # What the fixed choices cost.
        reached = t.d if t.d is not None else d_floor
        if fx.oscillation is not None:
            cap = _oscillation_cap(model, reached)
            if fx.oscillation > cap:
                costs.append(
                    f"spots overlap in rotation: at {reached:.2f} Å along the "
                    f"{max(model.cell[:3]):.0f} Å axis, images wider than {max(cap, 0):.2f}° "
                    f"overlap neighbouring orders; the fixed {fx.oscillation:g}° is wider"
                )
        if fx.distance is not None:
            edge, corner = detector_resolution(model.with_distance(fx.distance))
            if edge > reached:
                where = (
                    f"only towards the corners (corner {corner:.2f} Å)"
                    if corner <= reached
                    else f"not at all beyond the corner, {corner:.2f} Å"
                )
                costs.append(
                    f"resolution lost off the detector: at {fx.distance:g} mm the nearest edge "
                    f"is at {edge:.2f} Å, and the crystal is predicted to reach {reached:.2f} Å, "
                    f"recorded {where}"
                )
            a_max = max(model.cell[:3])
            spot_min = a_max * spot_mm * (1.0 + s2.spot_gap) / model.wavelength
            if fx.distance < spot_min:
                costs.append(
                    f"spots overlap on the detector: the {a_max:.0f} Å axis needs "
                    f"{spot_min:.0f} mm, not {fx.distance:g} mm"
                )
        if fx.range is not None or fx.start is not None:
            target = sweep.effective_target
            got = ev["native"] if mode == "native" else ev["anomalous"]
            if got < target - 0.005:
                costs.append(
                    f"incomplete: {100 * got:.1f}% {'' if mode == 'native' else 'anomalous '}"
                    f"completeness from {start:g}° over {width:g}°, against the "
                    f"{100 * target:.0f}% aimed for at this distance"
                )
        if dose is not None and limit is not None and dose.value > limit * (1 + 1e-6):
            costs.append(
                f"dose over the limit: {dose.value:.3g} MGy against {limit:.3g} MGy ({basis})"
                + ("" if fx.names() else ": the beam can't be attenuated enough")
            )
        costs.extend(_hardware_warnings(fx, osc, exposure, trans, hw))
        if hw.max_time is not None and exposure * images > hw.max_time * (1 + 1e-6):
            if fx.exposure is not None:
                cause = "the fixed exposure"
            elif width / hw.max_speed > hw.max_time:
                cause = "the goniometer's top speed"
            elif fx.oscillation is not None:
                cause = "the fixed oscillation, at the fastest frame rate"
            else:
                cause = "the fastest frame rate, with images as wide as spots allow"
            costs.append(
                f"over the collection-time limit: {exposure * images:.0f} s against "
                f"{hw.max_time:g} s, set by {cause}"
            )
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
            distance=float(dist),
            dose=dose,
            dose_limit=limit,
            dose_limit_basis=basis,
            isigma_limit=t.isigma,
            cc_half_limit=t.cc,
            multiplicity=ev["multiplicity"],
            completeness=ev["native"],
            anomalous_pairs=ev["anomalous_pairs"],
            symmetry=rec.range_for.candidate.point_group,
            fixed=fx.names(),
            limited_by=limited,
            notes=notes + dist_notes,
            warnings=costs,
        )
    return PlanResult(
        resolution=res,
        plans=plans,
        dose_rate=rates.analytic if rates is not None else None,
        dose_source=rates.source() if rates is not None else None,
        raddose3d_version=rates.version if rates is not None else None,
        energy_kev=energy,
        settings=ps,
        warnings=warnings,
    )


def to_json(result: PlanResult, inputs: dict | None = None) -> dict:
    ps = result.settings
    hw = ps.hardware

    def dose_json(d: Dose | None):
        if d is None:
            return None
        return {
            "mgy": d.value,
            "source": d.source,
            "analytic_mgy": d.analytic,
            "average_dwd_mgy": d.average_dwd,
            "max_mgy": d.max,
        }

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
            "source": result.dose_source,
            "raddose3d_version": result.raddose3d_version,
            "analytic_rate_gy_per_s": result.dose_rate,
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
        "fixed": {name: getattr(ps.fixed, name) for name in ps.fixed.names()},
        "hardware": {
            "distance_limits": list(hw.distance_limits),
            "min_exposure": hw.min_exposure,
            "max_speed": hw.max_speed,
            "min_transmission": hw.min_transmission,
            "min_oscillation": hw.min_oscillation,
            "max_time": hw.max_time,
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
                "dose": dose_json(p.dose),
                "dose_limit_mgy": p.dose_limit,
                "dose_limit_basis": p.dose_limit_basis,
                "isigma_limit": p.isigma_limit,
                "cc_half_limit": p.cc_half_limit,
                "multiplicity": p.multiplicity,
                "symmetry": p.symmetry,
                "completeness": p.completeness,
                "anomalous_pairs": p.anomalous_pairs,
                "fixed": p.fixed,
                "limited_by": p.limited_by,
                "notes": p.notes,
                "warnings": p.warnings,
            }
            for mode, p in result.plans.items()
        },
        "warnings": result.warnings,
    }
