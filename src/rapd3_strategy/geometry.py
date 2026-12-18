"""Stage 1, the geometry: completeness against start angle and rotation range."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .completeness import Sweep, sweep, unique_index
from .model import Model
from .predict import detector_resolution, lattice_points, observations
from .symmetry import Candidate, candidates, lattice_of

ASSUME = ("indexed", "metric-lowest", "metric-highest")


@dataclass(frozen=True)
class SymmetryResult:
    candidate: Candidate
    native: Sweep
    anomalous: Sweep


@dataclass(frozen=True)
class GeometryResult:
    model: Model
    d_min: float
    target: float
    ideal_detector: bool
    detector_d: tuple[float, float]
    results: tuple[SymmetryResult, ...]
    assumed: str

    @property
    def assumed_result(self) -> SymmetryResult:
        return next(r for r in self.results if r.candidate.name == self.assumed)


def geometry(
    model: Model,
    d_min: float,
    target: float = 0.99,
    step: float = 1.0,
    assume: str = "indexed",
    ideal_detector: bool = False,
    tolerance: float = 0.03,
) -> GeometryResult:
    """Completeness of every start and range, for every symmetry the crystal might have.

    ``assume`` names the candidate to collect for. If it is not among the candidates (the
    metric symmetry is the indexed one) the indexed symmetry is assumed.
    """
    if assume not in ASSUME:
        raise ValueError(f"assume must be one of {ASSUME}")
    lattice = lattice_of(model)
    hkl, s2 = lattice_points(lattice, d_min)
    obs = observations(model, lattice, hkl, ideal_detector=ideal_detector)
    results = []
    for cand in candidates(model, lattice, tolerance):
        sweeps = []
        for anomalous in (False, True):
            ids, n = unique_index(hkl, cand.ops, anomalous, s2, 1.0 / d_min**2)
            sweeps.append(sweep(obs, ids, n, target, step))
        results.append(SymmetryResult(cand, *sweeps))
    names = [r.candidate.name for r in results]
    return GeometryResult(
        model=model,
        d_min=d_min,
        target=target,
        ideal_detector=ideal_detector,
        detector_d=detector_resolution(model),
        results=tuple(results),
        assumed=assume if assume in names else "indexed",
    )


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _sweep_json(s: Sweep, coarse_widths) -> dict:
    best = s.best
    return {
        "n_unique": s.n_unique,
        "max_completeness": round(s.max_completeness, 5),
        "target_reached": s.target_reached,
        "effective_target": round(s.effective_target, 5),
        "min_range": _finite(round(s.min_range[best], 2)),
        "best_start": float(s.starts[best]),
        "starts": s.starts.tolist(),
        "min_range_by_start": [_finite(round(x, 2)) for x in s.min_range],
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
    m = result.model
    coarse = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 270, 360]
    return {
        "stage": "geometry",
        "input": {
            "space_group": m.space_group,
            "cell": [round(x, 3) for x in m.cell],
            "wavelength": m.wavelength,
            "snapshot_start": m.scan_start,
            "snapshot_width": m.scan_width,
        },
        "d_min": result.d_min,
        "target_completeness": result.target,
        "ideal_detector": result.ideal_detector,
        "detector_resolution": {
            "border_worst": round(result.detector_d[0], 3),
            "corner_best": round(result.detector_d[1], 3),
        },
        "angles": "degrees of the scanning axis, in the goniometer's own frame",
        "assumed": result.assumed,
        "symmetries": [
            {
                "name": r.candidate.name,
                "point_group": r.candidate.point_group,
                "crystal_system": r.candidate.crystal_system,
                "description": r.candidate.description,
                "assumed": r.candidate.name == result.assumed,
                "native": _sweep_json(r.native, coarse),
                "anomalous": _sweep_json(r.anomalous, coarse),
            }
            for r in result.results
        ],
    }
