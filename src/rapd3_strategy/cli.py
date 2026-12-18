"""Command line: ``rapd3-strategy geometry indexed.expt --d-min 2.0``."""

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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 < args.target <= 1:
        print("--target must be between 0 and 1", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"rapd3-strategy: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
