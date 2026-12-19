"""Command line: ``rapd3-strategy geometry indexed.expt --d-min 2.0`` and
``rapd3-strategy resolution integrated.expt integrated.refl``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .geometry import POLICIES, GeometryResult, Settings, geometry, to_json
from .model import read_experiments
from .predict import Recording
from .reflections_io import read_reflections
from .resolution import ResolutionResult, resolution
from .resolution import Settings as ResolutionSettings
from .resolution import to_json as resolution_json


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def _deg(x: float) -> str:
    return f"{x:6.1f}°" if np.isfinite(x) else "  none "


def format_table(result: GeometryResult) -> str:
    m, st = result.model, result.settings
    a, b, c, al, be, ga = m.cell
    w = result.wedges
    lines = [
        f"Space group as indexed: {m.space_group}",
        f"Cell: {a:.2f} {b:.2f} {c:.2f}  {al:.2f} {be:.2f} {ga:.2f}",
        f"Wavelength {m.wavelength:.4f} Å, detector at {m.distance:.1f} mm; "
        f"target {_pct(st.target).strip()} to {st.d_min:.2f} Å",
        "Wedges: "
        + ", ".join(f"{s:.0f}°+{x:.1f}°" for s, x in zip(w.starts, w.widths, strict=True))
        + f" ({w.layout}); crystal model from {w.used}",
    ]
    worst, best = result.detector_d
    if st.recording.ideal_detector:
        lines.append("Detector: ideal (every diffracted beam is recorded)")
    else:
        gaps = "with module gaps" if st.recording.gaps else "without module gaps"
        lines.append(
            f"Detector reaches {worst:.2f} Å at its nearest edge, {best:.2f} Å at a corner; {gaps}"
        )
    lines += [f"warning: {x}" for x in result.warnings]
    lines += [
        "",
        "Point group  Misfit  Data       Unique  Full turn  Range for target  Best start  Roles",
    ]
    for r in result.results:
        cand = r.candidate
        for label, s in (("native", r.native), ("anomalous", r.anomalous)):
            i = s.best
            n = f"~{s.n_unique}" if r.units.sampled else f"{s.n_unique}"
            lines.append(
                f"{cand.point_group:<12} {cand.misfit:6.4f}  {label:<10}{n:>7}   "
                f"{_pct(s.max_completeness)}   {_deg(s.min_range[i]):>10}        "
                f"{s.starts[i]:6.1f}°   {', '.join(cand.roles)}"
            )
    if any(r.units.sampled for r in result.results):
        lines.append("~ estimated from a sample of unique reflections")
    for mode, rec in result.recommendations.items():
        lines += [
            "",
            f"Recommended, {mode} ({rec.policy} policy, {rec.confidence} confidence): "
            f"start {rec.start:.0f}°, range {_deg(rec.range).strip()}",
            f"  range planned for point group {rec.range_for.candidate.point_group}, "
            f"start chosen for {rec.start_for.candidate.point_group}",
            "  from this start, the target is reached in: "
            + ", ".join(f"{pg} at {_deg(x).strip()}" for pg, x in rec.complete_at.items()),
        ]
        if rec.at:
            lines.append(
                f"  in that range: native {_pct(rec.at['native']).strip()}, anomalous "
                f"{_pct(rec.at['anomalous']).strip()}, anomalous pairs "
                f"{_pct(rec.at['anomalous_pairs']).strip()}, multiplicity {rec.at['multiplicity']}"
            )
    chosen = result.recommendations["native"].range_for
    widths = [10, 15, 20, 30, 45, 60, 90, 120, 180]
    for label, s in (("native", chosen.native), ("anomalous", chosen.anomalous)):
        lines += [
            "",
            f"Completeness, {label}, point group {chosen.candidate.point_group}: "
            "start angle (rows) by range (columns)",
            "start  " + "".join(f"{x:>7}°" for x in widths),
        ]
        step = 360.0 / len(s.starts)
        rows = sorted({s.index_of(x) for x in range(0, 360, 30)} | {s.best})
        for i in rows:
            star = "*" if i == s.best else " "
            lines.append(
                f"{i * step:5.0f}°{star}" + "".join(f"{_pct(s.at(i, x)):>8}" for x in widths)
            )
        lines.append("* best start")
    if result.evaluations:
        lines += ["", "Evaluated ranges:"]
        for e in result.evaluations:
            lines.append(
                f"  {e['point_group']:<5} start {e['start']:.1f}° range {e['range']:.1f}°: "
                f"native {_pct(e['native']).strip()}, anomalous {_pct(e['anomalous']).strip()}, "
                f"pairs {_pct(e['anomalous_pairs']).strip()}, multiplicity {e['multiplicity']}"
            )
    return "\n".join(lines)


def _geometry(args: argparse.Namespace) -> int:
    models = read_experiments(args.expt)
    if args.experiment is not None:
        models = [models[args.experiment]]
    rec = Recording(
        ideal_detector=args.ideal_detector,
        gaps=not args.no_gaps and not args.ideal_detector,
        gap_margin_px=args.gap_margin,
        min_zeta=args.min_zeta,
        sigma_m=args.sigma_m if args.sigma_m is not None else Recording().sigma_m,
        least_measured=args.least_measured,
    )
    settings = Settings(
        d_min=args.d_min,
        d_max=args.d_max,
        target=args.target,
        step=args.step,
        recording=rec,
        tolerance=args.tolerance,
        max_units=args.max_units,
        space_group=args.space_group,
        policy=args.policy,
        distance=args.distance,
        evaluate=tuple((s, w) for s, w in (args.evaluate or [])),
    )
    result = geometry(models, settings)
    print(format_table(result))
    doc = to_json(result)
    doc["input"]["expt"] = Path(args.expt).name
    Path(args.json).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"\nWrote {args.json}")
    return 0


def _d(x: float | None) -> str:
    return f"{x:.2f} Å" if x is not None else "beyond the prediction"


def format_resolution(result: ResolutionResult, wavelength: float) -> str:
    f = result.falloff
    s = result.settings
    lines = [
        f"Falloff: B = {f.b:.1f} ± {f.b_sigma:.1f} Å² over {f.dss_range[0] ** -0.5:.2f} to "
        f"{f.dss_range[1] ** -0.5:.2f} Å, from the snapshot's {s.intensities} intensities",
        "Noise model against the snapshot's own sigmas (1 where right): "
        + " ".join(f"{c['sigma_ratio']:.2f}" for c in result.check),
        "",
        f"Predicted for {s.range:g}° from {s.start:g}° at {s.exposure:g}× the snapshot's photons "
        f"per degree, merged in point group {result.point_group}:",
        "   d_max   d_min   mult  <I/sigma>  CC1/2",
    ]
    rows = [r for r in result.shells.rows() if r["completeness"] > 0]
    # Down to a little past where the data fade out; the JSON has every shell.
    last = next((i for i, r in enumerate(rows) if r["cc_half"] < 0.05), len(rows) - 1)
    for r in rows[: last + 1]:
        if r is not None:
            lines.append(
                f"  {r['d_max']:6.2f}  {r['d_min']:6.2f}  {r['multiplicity']:5.1f}"
                f"  {r['isigma']:9.1f}  {r['cc_half']:5.3f}"
            )
    lim_i, lim_c = result.isigma_limit, result.cc_half_limit

    def interval(lim):
        if lim.low is None or lim.high is None:
            return ""
        return f" ({lim.low:.2f} to {lim.high:.2f} for B ± 1 sigma)"

    lines += [
        "",
        "Resolution limits:",
        f"  snapshot's own, <I/sigma> = {s.snapshot_isigma:g} per reflection: "
        + _d(result.snapshot_limit),
        f"  predicted, merged <I/sigma> = {s.isigma:g}: {_d(lim_i.d)}{interval(lim_i)}",
        f"  predicted, CC1/2 = {s.cc_half:g}: {_d(lim_c.d)}{interval(lim_c)}",
    ]
    c = result.distance
    if c is not None:
        lines += [
            "",
            f"Detector distance: {c.distance:.0f} mm, set by {c.limited_by}; it puts "
            f"{c.edge_resolution:.2f} Å at the nearest edge and {c.corner_resolution:.2f} Å "
            f"in the corners (target {result.target:.2f} Å)",
        ]
    for w in result.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def _resolution(args: argparse.Namespace) -> int:
    models = read_experiments(args.expt)
    settings = ResolutionSettings(
        intensities=args.intensities,
        min_partiality=args.min_partiality,
        systematic=args.systematic,
        error_scale=args.error_scale,
        isigma=args.isigma,
        cc_half=args.cc_half,
        start=args.start,
        range=args.range,
        oscillation=args.oscillation,
        exposure=args.exposure,
        distance_limits=tuple(args.distance_limits),
    )
    result = resolution(models[0], read_reflections(args.refl), settings, args.space_group)
    print(format_resolution(result, models[0].wavelength))
    doc = resolution_json(result, {"expt": Path(args.expt).name, "refl": Path(args.refl).name})
    Path(args.json).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"\nWrote {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rapd3-strategy",
        description="Data-collection strategy for macromolecular crystallography.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser(
        "geometry",
        help="completeness against start angle and rotation range",
        description=(
            "From an indexed snapshot (a DIALS .expt), compute completeness, native and "
            "anomalous, for every start angle and rotation range, for every symmetry the "
            "crystal might have, and recommend a start and range."
        ),
    )
    g.add_argument("expt", type=Path, help="DIALS experiment list with an indexed crystal")
    g.add_argument("--d-min", type=float, required=True, help="target resolution, Å")
    g.add_argument("--d-max", type=float, default=0.0, help="low-resolution limit, Å (none)")
    g.add_argument("--target", type=float, default=0.99, help="target completeness (0.99)")
    g.add_argument("--step", type=float, default=1.0, help="start angle step, degrees (1)")
    g.add_argument(
        "--policy",
        choices=POLICIES,
        default="safe",
        help="symmetry to plan for: safe (default), likely, or given (needs --space-group)",
    )
    g.add_argument("--space-group", help="the space group, when it is known")
    g.add_argument("--distance", type=float, help="detector distance to plan for, mm")
    g.add_argument(
        "--experiment", type=int, help="use only this experiment of the list (default: all)"
    )
    g.add_argument(
        "--evaluate",
        nargs=2,
        type=float,
        action="append",
        metavar=("START", "RANGE"),
        help="also evaluate this start and range (repeatable)",
    )
    d = g.add_argument_group("what counts as recorded")
    d.add_argument(
        "--ideal-detector",
        action="store_true",
        help="count every diffracted beam, as if the detector caught everything",
    )
    d.add_argument("--no-gaps", action="store_true", help="ignore gaps between modules")
    d.add_argument("--gap-margin", type=float, default=2.0, help="pixels lost at module edges (2)")
    d.add_argument("--min-zeta", type=float, default=0.0, help="near-axis cut on |zeta| (none)")
    d.add_argument(
        "--sigma-m", type=float, help="mosaicity, degrees (default: from the .expt, else 0.1)"
    )
    d.add_argument(
        "--least-measured",
        type=float,
        default=0.6,
        help="fraction of a reflection's rocking curve a range must hold (0.6)",
    )
    t = g.add_argument_group("tuning")
    t.add_argument("--tolerance", type=float, default=0.03, help="cell tolerance for symmetry")
    t.add_argument(
        "--max-units", type=int, default=10000, help="sample above this many unique reflections"
    )
    g.add_argument(
        "--json", default="strategy_geometry.json", help="JSON output (strategy_geometry.json)"
    )
    g.set_defaults(func=_geometry)

    r = sub.add_parser(
        "resolution",
        help="resolution limits and detector distance",
        description=(
            "From a snapshot's integrated reflections (DIALS .refl or mxi .rflx) and its "
            "integrated .expt, fit the falloff of intensity with resolution, predict the "
            "merged <I/sigma> and CC1/2 of a sweep, and choose the detector distance."
        ),
    )
    r.add_argument("expt", type=Path, help="DIALS experiment list from integration")
    r.add_argument("refl", type=Path, help="integrated reflections: DIALS .refl or mxi .rflx")
    r.add_argument("--space-group", help="the space group, when it is known")
    r.add_argument(
        "--intensities",
        choices=("summation", "profile"),
        default="summation",
        help="intensities the reduction will merge: summation (default, conservative) or "
        "profile, with the gain measured on the snapshot",
    )
    w = r.add_argument_group("the sweep to predict")
    w.add_argument("--start", type=float, default=0.0, help="start angle, degrees (0)")
    w.add_argument("--range", type=float, default=360.0, help="rotation range, degrees (360)")
    w.add_argument("--oscillation", type=float, help="degrees per image (the snapshot's)")
    w.add_argument(
        "--exposure",
        type=float,
        default=1.0,
        help="photons per degree, relative to the snapshot's (1)",
    )
    c = r.add_argument_group("criteria")
    c.add_argument("--isigma", type=float, default=2.0, help="merged <I/sigma> at the limit (2)")
    c.add_argument("--cc-half", type=float, default=0.3, help="CC1/2 at the limit (0.3)")
    c.add_argument(
        "--min-partiality", type=float, default=0.5, help="least partiality fitted (0.5)"
    )
    c.add_argument("--systematic", type=float, default=0.02, help="k in sigma = ... + k I (0.02)")
    c.add_argument("--error-scale", type=float, default=1.0, help="sigmas times this (1)")
    r.add_argument(
        "--distance-limits",
        type=float,
        nargs=2,
        default=(100.0, 1000.0),
        metavar=("MIN", "MAX"),
        help="detector distance limits, mm (100 1000; a beamline sets its own)",
    )
    r.add_argument(
        "--json",
        default="strategy_resolution.json",
        help="JSON output (strategy_resolution.json)",
    )
    r.set_defaults(func=_resolution)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "geometry" and not 0 < args.target <= 1:
        print("--target must be between 0 and 1", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"rapd3-strategy: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
