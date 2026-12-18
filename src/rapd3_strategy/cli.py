"""Command line: ``rapd3-strategy geometry indexed.expt --d-min 2.0``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .geometry import ASSUME, GeometryResult, geometry, to_json
from .model import read_expt


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def _deg(x: float) -> str:
    return f"{x:6.1f}°" if np.isfinite(x) else "  none "


def format_table(result: GeometryResult) -> str:
    m = result.model
    a, b, c, al, be, ga = m.cell
    lines = [
        f"Space group as indexed: {m.space_group}",
        f"Cell: {a:.2f} {b:.2f} {c:.2f}  {al:.2f} {be:.2f} {ga:.2f}",
        f"Wavelength {m.wavelength:.4f} Å; target {_pct(result.target).strip()} "
        f"to {result.d_min:.2f} Å",
    ]
    worst, best = result.detector_d
    if result.ideal_detector:
        lines.append("Detector: ideal (every diffracted beam is recorded)")
    else:
        lines.append(
            f"Detector reaches {worst:.2f} Å at its nearest edge, {best:.2f} Å at a corner"
        )
        if result.d_min < best:
            lines.append(
                f"  warning: {result.d_min:.2f} Å is beyond the detector; "
                "completeness is limited by it"
            )
    lines += [
        "",
        "Symmetry       Point group  Data       Unique  Full turn  Range for target  Best start",
    ]
    for r in result.results:
        mark = "*" if r.candidate.name == result.assumed else " "
        for label, s in (("native", r.native), ("anomalous", r.anomalous)):
            i = s.best
            lines.append(
                f"{mark}{r.candidate.name:<14} {r.candidate.point_group:<12} {label:<10}"
                f"{s.n_unique:>7}   {_pct(s.max_completeness)}   {_deg(s.min_range[i]):>10}"
                f"        {s.starts[i]:6.1f}°"
            )
    lines.append("* assumed for the strategy")
    if any(not s.target_reached for r in result.results for s in (r.native, r.anomalous)):
        lines.append(
            "  where a full turn is short of the target, the range is for "
            f"{_pct(result.target).strip()} of what a full turn records"
        )
    for r in result.results:
        lines.append(f"  {r.candidate.name}: {r.candidate.description}")

    chosen = result.assumed_result
    widths = [10, 15, 20, 30, 45, 60, 90, 120, 180]
    for label, s in (("native", chosen.native), ("anomalous", chosen.anomalous)):
        lines += [
            "",
            f"Completeness, {label}, point group {chosen.candidate.point_group}: "
            "start angle (rows) by range (columns)",
            "start  " + "".join(f"{w:>7}°" for w in widths),
        ]
        rows = sorted(set(range(0, 360, 30)) | {int(s.best)})
        for i in rows:
            if i >= len(s.starts):
                continue
            star = "*" if i == s.best else " "
            lines.append(
                f"{s.starts[i]:5.0f}°{star}" + "".join(f"{_pct(s.at(i, w)):>8}" for w in widths)
            )
        lines.append("* best start")
    return "\n".join(lines)


def _geometry(args: argparse.Namespace) -> int:
    model = read_expt(args.expt, experiment=args.experiment)
    result = geometry(
        model,
        d_min=args.d_min,
        target=args.target,
        step=args.step,
        assume=args.assume,
        ideal_detector=args.ideal_detector,
        tolerance=args.tolerance,
    )
    print(format_table(result))
    doc = to_json(result)
    doc["input"]["expt"] = str(args.expt)
    doc["version"] = __version__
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
            "anomalous, for every start angle and rotation range, and the smallest range "
            "reaching the target completeness. Reports every symmetry the crystal might "
            "have, and assumes the indexed one unless told otherwise."
        ),
    )
    g.add_argument("expt", type=Path, help="DIALS experiment list with an indexed crystal")
    g.add_argument("--d-min", type=float, required=True, help="target resolution, Å")
    g.add_argument("--target", type=float, default=0.99, help="target completeness (0.99)")
    g.add_argument("--step", type=float, default=1.0, help="start angle step, degrees (1)")
    g.add_argument(
        "--assume",
        choices=ASSUME,
        default="indexed",
        help="symmetry to collect for (indexed: the safe choice)",
    )
    g.add_argument(
        "--ideal-detector",
        action="store_true",
        help="count every diffracted beam, as if the detector could be moved to catch it",
    )
    g.add_argument(
        "--tolerance",
        type=float,
        default=0.03,
        help="relative tolerance on the cell for its metric symmetry (0.03)",
    )
    g.add_argument("--experiment", type=int, default=0, help="experiment in the list (0)")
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
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
