"""Stage 1, the geometry: completeness against start angle and rotation range."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import __version__
from .completeness import Sweep, evaluate, sweeps
from .model import Model
from .predict import Recording, detector_resolution
from .reflections import Enumerated, Units, expected_lattice_points, sampled_units
from .symmetry import Candidate, candidates, lattice_of

SCHEMA = "rapd3-strategy/geometry/1"
POLICIES = ("safe", "likely", "given")
TIGHT_MISFIT = 0.01  # a cell this close to a higher symmetry makes it the likely one
SEPARATED = 30.0  # degrees between wedges for their symmetry evidence to count
AVERAGE_SPREAD = 0.5  # degrees: wedges agreeing this well are averaged
START_SLACK = (2.0, 0.1)  # degrees, fraction: how much later the likely symmetry may finish
MAX_ENUMERATED = 300_000  # lattice points; above this, sample


@dataclass(frozen=True)
class Settings:
    d_min: float
    d_max: float = 0.0
    target: float = 0.99
    step: float = 1.0
    recording: Recording = field(default_factory=Recording)
    tolerance: float = 0.03
    max_units: int = 10_000
    space_group: str | None = None
    policy: str = "safe"
    distance: float | None = None
    evaluate: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class Wedges:
    """The snapshot's wedges and how well their crystal models agree."""

    starts: tuple[float, ...]
    widths: tuple[float, ...]
    layout: str  # separated, consecutive or single
    spread: float  # degrees: largest orientation difference from the first wedge
    used: str  # how the crystal model was taken from them

    @classmethod
    def of(cls, models: list[Model]) -> tuple[Wedges, Model]:
        starts = tuple(m.scan_start for m in models)
        widths = tuple(m.scan_width for m in models)
        centres = [(s + w / 2) % 360 for s, w in zip(starts, widths, strict=True)]
        sep = 0.0
        for i, a in enumerate(centres):
            for b in centres[i + 1 :]:
                d = abs(a - b) % 360
                sep = max(sep, min(d, 360 - d))
        layout = "consecutive" if len(models) > 1 else "single"
        if sep >= SEPARATED:
            layout = "separated"
        u0 = models[0].orientation
        spread = 0.0
        for m in models[1:]:
            r = m.orientation @ u0.T
            cos = np.clip((np.trace(r) - 1) / 2, -1, 1)
            spread = max(spread, float(np.degrees(np.arccos(cos))))
        model = models[0]
        used = "the only wedge" if len(models) == 1 else "the first wedge"
        if len(models) > 1 and spread <= AVERAGE_SPREAD:
            model = replace(model, real_space=np.mean([m.real_space for m in models], axis=0))
            used = "the average of all wedges"
        return cls(starts, widths, layout, spread, used), model


@dataclass(frozen=True)
class SymmetryResult:
    candidate: Candidate
    units: Units
    native: Sweep
    anomalous: Sweep

    def sweep(self, mode: str) -> Sweep:
        return self.native if mode == "native" else self.anomalous


@dataclass(frozen=True)
class Recommendation:
    """Where to start and how far to rotate, for native or anomalous data."""

    mode: str
    policy: str
    confidence: str
    start: float
    range: float
    range_for: SymmetryResult  # the symmetry the range is planned for
    start_for: SymmetryResult  # the symmetry the start is chosen for
    complete_at: dict[str, float]  # point group -> range from this start reaching target
    at: dict  # evaluation of the recommended range in the range's symmetry


@dataclass(frozen=True)
class GeometryResult:
    model: Model
    settings: Settings
    wedges: Wedges
    detector_d: tuple[float, float]
    results: tuple[SymmetryResult, ...]
    recommendations: dict[str, Recommendation]
    warnings: tuple[str, ...]
    evaluations: tuple[dict, ...] = ()

    def role(self, role: str) -> SymmetryResult | None:
        return next((r for r in self.results if role in r.candidate.roles), None)


def _choose(results, settings: Settings, layout: str):
    def role(name):
        return next((r for r in results if name in r.candidate.roles), None)

    given = role("given")
    lowest = role("metric-lowest")
    indexed = role("indexed")
    if given is not None:
        likely = given
    elif lowest.candidate.misfit <= TIGHT_MISFIT:
        likely = lowest
    else:
        likely = indexed
    if given is not None:
        safe = given
    elif role("triclinic") is not None:
        safe = role("triclinic")
    else:
        safe = min((indexed, likely), key=lambda r: len(r.candidate.ops))
    if settings.policy == "given":
        if given is None:
            raise ValueError("the 'given' policy needs a space group")
        range_for = start_for = given
    elif settings.policy == "likely":
        range_for = start_for = likely
    else:
        range_for, start_for = safe, likely
    if given is not None:
        confidence = "high"
    elif layout == "separated":
        confidence = "medium"
    else:
        confidence = "low"
    return range_for, start_for, confidence


def _start(likely: Sweep, safe: Sweep) -> int:
    """The start to recommend: among the starts from which the likely symmetry is complete
    nearly as soon as it can be (within START_SLACK), the one needing the least rotation
    for the safe symmetry."""
    best = float(np.min(likely.min_range))
    if not np.isfinite(best):
        return int(np.argmin(safe.min_range))
    slack = max(START_SLACK[0], START_SLACK[1] * best)
    ok = likely.min_range <= best + slack
    return int(np.argmin(np.where(ok, safe.min_range + 1e-6 * likely.min_range, np.inf)))


def geometry(models: Model | list[Model], settings: Settings) -> GeometryResult:
    """Completeness of every start and range for every symmetry the crystal might have,
    and the start and range to collect."""
    models = [models] if isinstance(models, Model) else list(models)
    if settings.policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    wedges, model = Wedges.of(models)
    warnings = []
    if len(models) > 1 and wedges.spread > AVERAGE_SPREAD:
        warnings.append(
            f"the wedges' crystal models differ by {wedges.spread:.1f}°: refine them together, "
            "with the beam and detector fixed; the first wedge's model is used"
        )
    if settings.distance is not None:
        model = model.with_distance(settings.distance)
    lattice = lattice_of(model)
    rec = settings.recording
    if model.sigma_m is not None and rec.sigma_m == Recording().sigma_m:
        rec = replace(rec, sigma_m=float(model.sigma_m))
    triclinic = (
        wedges.layout != "separated" and not settings.space_group and settings.policy == "safe"
    )
    cands = candidates(model, lattice, settings.tolerance, settings.space_group, triclinic)
    n_points = expected_lattice_points(lattice, settings.d_min, settings.d_max)
    enumerated = None
    results = []
    for cand in cands:
        n_units = n_points / (2 * len(cand.ops))
        if n_units <= settings.max_units and n_points <= MAX_ENUMERATED:
            if enumerated is None:
                enumerated = Enumerated(model, lattice, settings.d_min, settings.d_max, rec)
            units = enumerated.units(cand.ops)
        else:
            units = sampled_units(
                model, lattice, cand.ops, settings.d_min, settings.d_max, rec, settings.max_units
            )
        native, anomalous = sweeps(units, settings.target, settings.step)
        results.append(SymmetryResult(cand, units, native, anomalous))
    range_for, start_for, confidence = _choose(results, settings, wedges.layout)
    if range_for.candidate.roles == ("triclinic",):
        warnings.append(
            "the snapshot's frames are too close together to judge the symmetry, so the "
            "range is planned for P1: give the space group, or take snapshots 90° apart"
        )
    recs = {}
    for mode in ("native", "anomalous"):
        i = _start(start_for.sweep(mode), range_for.sweep(mode))
        start = float(start_for.sweep(mode).starts[i])
        width = float(range_for.sweep(mode).min_range[i])
        recs[mode] = Recommendation(
            mode=mode,
            policy=settings.policy,
            confidence=confidence,
            start=start,
            range=width,
            range_for=range_for,
            start_for=start_for,
            complete_at={
                r.candidate.point_group: float(r.sweep(mode).min_range[i]) for r in results
            },
            at=evaluate(range_for.units, start, width) if np.isfinite(width) else {},
        )
    evaluations = tuple(
        {"point_group": r.candidate.point_group, **evaluate(r.units, s, w)}
        for s, w in settings.evaluate
        for r in results
    )
    worst, best = detector_resolution(model)
    if not rec.ideal_detector and settings.d_min < best:
        warnings.append(
            f"{settings.d_min:.2f} Å is beyond the detector's corner ({best:.2f} Å); "
            "completeness is limited by it"
        )
    return GeometryResult(
        model=model,
        settings=replace(settings, recording=rec),
        wedges=wedges,
        detector_d=(worst, best),
        results=tuple(results),
        recommendations=recs,
        warnings=tuple(warnings),
        evaluations=evaluations,
    )


def _finite(x: float, nd: int = 2) -> float | None:
    return round(float(x), nd) if np.isfinite(x) else None


def _sweep_json(s: Sweep, coarse_widths) -> dict:
    best = s.best
    return {
        "n_unique": s.n_unique,
        "max_completeness": round(s.max_completeness, 5),
        "target_reached": s.target_reached,
        "effective_target": round(s.effective_target, 5),
        "min_range": _finite(s.min_range[best]),
        "best_start": float(s.starts[best]),
        "starts": s.starts.tolist(),
        "min_range_by_start": [_finite(x) for x in s.min_range],
        "completeness_at_best_start": {
            "ranges": s.widths.tolist(),
            "completeness": [round(float(c), 5) for c in s.curve[best]],
        },
        "grid": {
            "ranges": list(coarse_widths),
            "completeness": [
                [round(s.at(i, w), 4) for w in coarse_widths] for i in range(len(s.starts))
            ],
        },
    }


def to_json(result: GeometryResult) -> dict:
    """Everything the stage worked out, for other programs."""
    m, st, rec = result.model, result.settings, result.settings.recording
    coarse = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 270, 360]
    return {
        "schema": SCHEMA,
        "version": __version__,
        "input": {
            "space_group": m.space_group,
            "cell": [round(x, 3) for x in m.cell],
            "wavelength": m.wavelength,
            "distance": round(m.distance, 2),
            "wedges": [
                {"start": s, "width": w}
                for s, w in zip(result.wedges.starts, result.wedges.widths, strict=True)
            ],
            "wedge_layout": result.wedges.layout,
            "orientation_spread": round(result.wedges.spread, 3),
            "crystal_model": result.wedges.used,
        },
        "settings": {
            "d_min": st.d_min,
            "d_max": st.d_max or None,
            "target_completeness": st.target,
            "start_step": st.step,
            "policy": st.policy,
            "space_group": st.space_group,
            "tolerance": st.tolerance,
            "max_units": st.max_units,
            "ideal_detector": rec.ideal_detector,
            "module_gaps": rec.gaps,
            "gap_margin_px": rec.gap_margin_px,
            "min_zeta": rec.min_zeta,
            "sigma_m": round(rec.sigma_m, 4),
            "least_measured": rec.least_measured,
        },
        "angles": "degrees of the scanning axis, in the goniometer's own frame",
        "detector_resolution": {
            "border_worst": round(result.detector_d[0], 3),
            "corner_best": round(result.detector_d[1], 3),
        },
        "warnings": list(result.warnings),
        "recommendations": {
            mode: {
                "policy": r.policy,
                "confidence": r.confidence,
                "start": r.start,
                "range": _finite(r.range),
                "range_point_group": r.range_for.candidate.point_group,
                "start_point_group": r.start_for.candidate.point_group,
                "complete_at": {pg: _finite(x) for pg, x in r.complete_at.items()},
                "at_recommendation": r.at,
            }
            for mode, r in result.recommendations.items()
        },
        "symmetries": [
            {
                "roles": list(r.candidate.roles),
                "point_group": r.candidate.point_group,
                "crystal_system": r.candidate.crystal_system,
                "metric_misfit": round(r.candidate.misfit, 5),
                "sampled": r.units.sampled,
                "native": _sweep_json(r.native, coarse),
                "anomalous": _sweep_json(r.anomalous, coarse),
            }
            for r in result.results
        ],
        "evaluations": list(result.evaluations),
    }
