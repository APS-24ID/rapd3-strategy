"""Command line: ``rapd3-strategy geometry indexed.expt --d-min 2.0``,
``rapd3-strategy resolution integrated.expt integrated.refl`` and
``rapd3-strategy plan integrated.expt integrated.refl --flux ... --beam W H``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .dose import DoseLimits
from .geometry import POLICIES, GeometryResult, Settings, geometry, to_json
from .model import read_experiments
from .plan import DOSE_MODELS, Fixed, Hardware, PlanResult, PlanSettings, plan
from .plan import to_json as plan_json
from .predict import Recording
from .raddose import ENV_JAR, ENV_JAVA, Raddose3d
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


def _dose(p) -> str:
    d = p.dose
    if d is None:
        return "not computed (no flux)"
    text = f"{d.value:.3g} MGy"
    if d.source == "raddose3d":
        text += (
            f" (RADDOSE-3D, diffraction-weighted at the end; wedge average {d.average_dwd:.3g}, "
            f"max {d.max:.3g}; closed form {d.analytic:.3g})"
        )
    else:
        text += " (closed form)"
    if p.dose_limit is not None:
        text += f"; limit {p.dose_limit:.3g} MGy: {p.dose_limit_basis}"
    return text


def format_plan(result: PlanResult) -> str:
    ps = result.settings
    hw = ps.hardware
    lines = []
    if result.dose_source == "raddose3d":
        lines.append(
            f"Dose from RADDOSE-3D {result.raddose3d_version} ({result.energy_kev:.2f} keV)"
        )
    elif result.dose_source == "analytic":
        lines.append(
            f"Dose from the closed form: {result.dose_rate / 1e6:.3g} MGy/s at full "
            f"transmission ({result.energy_kev:.2f} keV)"
        )
    lines.append(f"Falloff B from the snapshot: {result.resolution.falloff.b:.1f} Å²")
    for mode, p in result.plans.items():

        def fix(name, text, p=p):
            return text + (" (fixed)" if name in p.fixed else "")

        lines += [
            "",
            f"{mode.capitalize()} plan ({p.symmetry}):",
            "  "
            + ", ".join(
                [
                    fix("start", f"start {p.start:g}°"),
                    fix("range", f"range {p.range:g}°"),
                    fix("oscillation", f"{p.oscillation:g}° per image"),
                    f"{p.images} images",
                ]
            ),
            "  "
            + fix("exposure", f"exposure {p.exposure:.4g} s per image")
            + " at "
            + fix("transmission", f"{100 * p.transmission:.3g}% transmission")
            + f", {p.time:.1f} s in all",
            "  " + fix("distance", f"detector distance {p.distance:.0f} mm"),
            f"  dose {_dose(p)}",
            f"  predicted: merged <I/sigma> = {result.resolution.settings.isigma:g} at "
            f"{_d(p.isigma_limit)}, CC1/2 = {result.resolution.settings.cc_half:g} at "
            f"{_d(p.cc_half_limit)}",
            f"  completeness {100 * p.completeness:.1f}%, anomalous pairs "
            f"{100 * p.anomalous_pairs:.1f}%, multiplicity {p.multiplicity:.1f}",
            "  limited by: " + ", ".join(p.limited_by),
        ]
        lines += [f"  note: {n}" for n in p.notes]
        lines += [f"  warning: {w}" for w in p.warnings]
    lines += [
        "",
        "PLACEHOLDER hardware limits, until NE-CAT supplies its own: "
        f"distance {hw.distance_limits[0]:g}-{hw.distance_limits[1]:g} mm, "
        f"exposure from {hw.min_exposure:g} s, goniometer to {hw.max_speed:g}°/s, "
        f"transmission from {hw.min_transmission:g}, oscillation from {hw.min_oscillation:g}°, "
        + (f"at most {hw.max_time:g} s a plan" if hw.max_time is not None else "no time limit"),
    ]
    lines += [f"warning: {w}" for w in result.warnings]
    return "\n".join(lines)


def _plan(args: argparse.Namespace) -> int:
    models = read_experiments(args.expt)
    hw = Hardware(
        distance_limits=tuple(args.distance_limits),
        min_exposure=args.min_exposure,
        max_speed=args.max_speed,
        min_transmission=args.min_transmission,
        min_oscillation=args.min_oscillation,
        max_time=args.max_time if args.max_time > 0 else None,
    )
    fixed = Fixed(
        oscillation=args.oscillation,
        distance=args.distance,
        start=args.start,
        range=args.range,
        exposure=args.exposure,
        transmission=args.transmission,
    )
    settings = PlanSettings(
        flux=args.flux,
        beam_um=tuple(args.beam) if args.beam else None,
        beam_profile=args.beam_profile,
        crystal_um=tuple(args.crystal) if args.crystal else None,
        energy_kev=args.energy,
        solvent_fraction=args.solvent,
        snapshot_exposure=args.snapshot_exposure,
        snapshot_transmission=args.snapshot_transmission,
        dose_model=args.dose_model,
        raddose3d=Raddose3d(
            jar=args.raddose3d_jar, java=args.raddose3d_java, seed=args.raddose3d_seed
        ),
        temperature=args.temperature,
        limits=DoseLimits(override=args.dose_limit),
        b_per_mgy=args.b_per_mgy,
        aim=args.aim,
        multiplicity=args.multiplicity,
        fixed=fixed,
        hardware=hw,
        space_group=args.space_group,
        policy=args.policy,
        stage2=ResolutionSettings(intensities=args.intensities, probe=0.6),
    )
    try:
        result = plan(models, read_reflections(args.refl), settings)
    except ValueError as e:
        print(f"rapd3-strategy plan: {e}", file=sys.stderr)
        return 2
    print(format_plan(result))
    doc = plan_json(result, {"expt": Path(args.expt).name, "refl": Path(args.refl).name})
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
        help="detector distance limits, mm (PLACEHOLDER 100 1000 until NE-CAT supplies its own)",
    )
    r.add_argument(
        "--json",
        default="strategy_resolution.json",
        help="JSON output (strategy_resolution.json)",
    )
    r.set_defaults(func=_resolution)

    hw0 = Hardware()
    p = sub.add_parser(
        "plan",
        help="exposure, transmission, oscillation, range and dose",
        description=(
            "Stages 2, 1 and 3 in turn: resolution and distance, the range at that distance, "
            "then the oscillation, the dose to spend and the exposure and transmission that "
            "deliver it, for a native and an anomalous plan."
        ),
    )
    p.add_argument("expt", type=Path, help="DIALS experiment list from integration")
    p.add_argument("refl", type=Path, help="integrated reflections: DIALS .refl or mxi .rflx")
    p.add_argument("--space-group", help="the space group, when it is known")
    p.add_argument("--policy", choices=POLICIES, default="safe", help="symmetry policy (safe)")
    p.add_argument(
        "--intensities",
        choices=("summation", "profile"),
        default="summation",
        help="intensities the reduction will merge (summation)",
    )
    b = p.add_argument_group("beam and crystal (from the collection stream)")
    b.add_argument("--flux", type=float, help="photons/s at the sample at full transmission")
    b.add_argument("--beam", type=float, nargs=2, metavar=("W", "H"), help="beam size, µm")
    b.add_argument("--beam-profile", choices=("tophat", "gaussian"), default="tophat")
    b.add_argument(
        "--crystal",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="crystal size, µm: horizontal, vertical, along the beam (default: the beam's)",
    )
    b.add_argument("--energy", type=float, help="keV (default: the snapshot's)")
    b.add_argument("--solvent", type=float, default=0.5, help="solvent fraction (0.5)")
    b.add_argument("--snapshot-exposure", type=float, required=True, help="snapshot's s per image")
    b.add_argument(
        "--snapshot-transmission", type=float, default=1.0, help="snapshot's transmission (1)"
    )
    q = p.add_argument_group("dose")
    q.add_argument("--temperature", choices=("100K", "room"), default="100K")
    q.add_argument(
        "--dose-limit",
        type=float,
        help="MGy, for every plan (default: min(30, 10 × d) native, 5 anomalous, 0.2 room "
        "temperature)",
    )
    q.add_argument("--b-per-mgy", type=float, default=1.0, help="rise in B with dose, Å²/MGy (1)")
    q.add_argument("--aim", type=float, help="spend only the dose that reaches this, Å")
    q.add_argument("--multiplicity", type=float, default=3.5, help="native multiplicity aim (3.5)")
    q.add_argument(
        "--dose-model",
        choices=DOSE_MODELS,
        default="auto",
        help="auto (RADDOSE-3D when it can run, else the closed form), raddose3d or analytic",
    )
    q.add_argument("--raddose3d-jar", help=f"RADDOSE-3D's jar (default: ${ENV_JAR})")
    q.add_argument("--raddose3d-java", help=f"java to run it (default: ${ENV_JAVA}, else java)")
    q.add_argument("--raddose3d-seed", type=int, default=1, help="its random seed (1)")
    x = p.add_argument_group(
        "fixed choices (the plan solves the rest around them, and warns of their cost)"
    )
    x.add_argument("--oscillation", type=float, help="degrees per image")
    x.add_argument("--distance", type=float, help="detector distance, mm")
    x.add_argument("--start", type=float, help="start angle, degrees")
    x.add_argument("--range", type=float, help="total rotation, degrees")
    x.add_argument("--exposure", type=float, help="s per image")
    x.add_argument("--transmission", type=float, help="0 to 1")
    h = p.add_argument_group("hardware (PLACEHOLDERS until NE-CAT supplies its own)")
    h.add_argument(
        "--distance-limits",
        type=float,
        nargs=2,
        default=hw0.distance_limits,
        metavar=("MIN", "MAX"),
        help="detector distance, mm (100 1000)",
    )
    h.add_argument("--min-exposure", type=float, default=hw0.min_exposure, help="s (0.002)")
    h.add_argument("--max-speed", type=float, default=hw0.max_speed, help="°/s (90)")
    h.add_argument("--min-transmission", type=float, default=hw0.min_transmission, help="(0.001)")
    h.add_argument(
        "--min-oscillation", type=float, default=hw0.min_oscillation, help="degrees (0.01)"
    )
    h.add_argument(
        "--max-time",
        type=float,
        default=hw0.max_time,
        help="collection time a plan may take, s (300; 0 for no limit)",
    )
    p.add_argument("--json", default="strategy_plan.json", help="JSON output (strategy_plan.json)")
    p.set_defaults(func=_plan)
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
