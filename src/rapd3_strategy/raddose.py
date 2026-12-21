"""RADDOSE-3D (Zeldin, Gerstel & Garman 2013; Bury et al. 2018), run as a separate program.

RADDOSE-3D is AGPL and written in Java. It is never bundled with this MIT package: it is
found at run time, through settings or the environment variables ``RADDOSE3D_JAR`` (the
jar) and ``RADDOSE3D_JAVA`` (the java executable; default ``java`` on the PATH). When
either is missing, or a run fails, the plan falls back to the closed-form dose
(``dose.py``) and says so.

Conventions. RADDOSE-3D's beam runs along its z axis and its crystal turns about its y
axis. Here the spindle is horizontal, so a crystal given as (along the spindle, across it,
along the beam) is RADDOSE-3D's (y, x, z), and a beam given as (along the spindle, across
it) is RADDOSE-3D's (y, x). Its flux is the flux after collimation: a top-hat beam is
written as a collimated beam of the given size, a Gaussian one as uncollimated, with the
given full widths at half maximum.

Dose is linear in the photons, so it runs once at a nominal exposure for a plan's wedge
and the plan scales the result. The dose compared with limits is the diffraction-weighted
dose at the end of the wedge (Zeldin et al. 2013): the dose of the volume that diffracts,
weighted as it diffracts. For a beam that covers the crystal evenly it equals the average
dose the closed form computes; for a crystal larger than the beam, or a Gaussian beam
whose tails reach the whole crystal, it is the meaningful one. The wedge's average
diffraction-weighted dose, the averages over the exposed region and the whole crystal, and
the maximum are reported alongside.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .dose import RESIDUE, Beam, Crystal

ENV_JAR = "RADDOSE3D_JAR"
ENV_JAVA = "RADDOSE3D_JAVA"
NOMINAL_EXPOSURE = 10.0  # s at full transmission over the wedge; results are per second
VOXELS_ACROSS = 20  # voxels along the crystal's shortest edge
RESIDUE_MASS = 109.5  # Da, of dose.RESIDUE


@dataclass(frozen=True)
class Raddose3d:
    """Where RADDOSE-3D is, and how to run it."""

    jar: str | None = None  # default: $RADDOSE3D_JAR
    java: str | None = None  # default: $RADDOSE3D_JAVA, else java on the PATH
    seed: int = 1  # RADDOSE-3D's Monte Carlo seed, so runs repeat
    timeout: float = 120.0  # s
    enabled: bool = True

    def locate(self) -> tuple[str, str] | str:
        """(java, jar), or the reason it can't run."""
        if not self.enabled:
            return "RADDOSE-3D turned off"
        jar = self.jar or os.environ.get(ENV_JAR)
        if not jar:
            return f"no RADDOSE-3D jar given (set {ENV_JAR})"
        if not Path(jar).is_file():
            return "the RADDOSE-3D jar given is not a file"
        java = self.java or os.environ.get(ENV_JAVA) or shutil.which("java")
        if not java or not (Path(java).is_file() or shutil.which(java)):
            return f"no java found (set {ENV_JAVA})"
        return java, jar


@dataclass(frozen=True)
class RaddoseDose:
    """Gy per second of exposure at full transmission, over one wedge."""

    last_dwd: float  # diffraction-weighted dose at the end of the wedge: compared with limits
    dwd: float  # average diffraction-weighted dose over the wedge
    exposed: float  # average dose over the exposed region
    whole: float  # average over the whole crystal
    max: float
    used_volume: float  # per cent of the crystal exposed
    version: str


def _residues(cell, solvent_fraction: float) -> float:
    """Residues per unit cell that fill the protein's share of it at 1.35 g/cm³."""
    from math import cos, radians, sqrt

    a, b, c, al, be, ga = cell
    ca, cb, cg = (cos(radians(x)) for x in (al, be, ga))
    volume = a * b * c * sqrt(1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg)
    grams = (1.0 - solvent_fraction) * volume * 1e-24 * 1.35
    return grams * 6.02214076e23 / RESIDUE_MASS


def input_text(beam: Beam, crystal: Crystal, energy_kev: float, cell, width: float) -> str:
    along, across, depth = crystal.size_um
    ppm = min(2.0, max(0.05, VOXELS_ACROSS / min(crystal.size_um)))
    n_res = _residues(cell, crystal.composition.solvent_fraction)
    sulfur = n_res * RESIDUE["S"]
    bw, bh = beam.size_um  # along the spindle, across it
    if beam.profile == "tophat":
        beam_lines = ["Type TopHat", f"Collimation Rectangular {bh:.4g} {bw:.4g}"]
    elif beam.profile == "gaussian":
        beam_lines = ["Type Gaussian", f"FWHM {bh:.4g} {bw:.4g}"]
    else:
        raise ValueError(f"beam profile must be tophat or gaussian, not {beam.profile}")
    lines = [
        "Crystal",
        "Type Cuboid",
        f"Dimensions {across:.4g} {along:.4g} {depth:.4g}",
        f"PixelsPerMicron {ppm:.4g}",
        "AbsCoefCalc RD3D",
        "UnitCell " + " ".join(f"{x:.4f}" for x in cell),
        "NumMonomers 1",
        f"NumResidues {max(1, round(n_res))}",
        f"ProteinHeavyAtoms S {sulfur:.2f}",
        f"SolventFraction {crystal.composition.solvent_fraction:.4f}",
        "",
        "Beam",
        *beam_lines,
        f"Flux {beam.flux:.6g}",
        f"Energy {energy_kev:.5g}",
        "",
        f"Wedge 0 {width:.4f}",
        f"ExposureTime {NOMINAL_EXPOSURE:g}",
        "",
    ]
    return "\n".join(lines)


def run_input(rd: Raddose3d, text: str, seed: int | None = None) -> tuple[dict, str]:
    """Run RADDOSE-3D on an input file's ``text``: its summary row (column name to value,
    as text) and its version. Raises RuntimeError on failure."""
    where = rd.locate()
    if isinstance(where, str):
        raise RuntimeError(where)
    java, jar = where
    seed = rd.seed if seed is None else seed
    with tempfile.TemporaryDirectory(prefix="rapd3-raddose-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "input.txt").write_text(text)
        cmd = [java, "-jar", jar, "-i", "input.txt", "-s", str(seed), "-p", "rd_"]
        cmd += ["-o", "SummaryCSV:Summary.csv"]
        try:
            proc = subprocess.run(
                cmd, cwd=tmp, capture_output=True, text=True, timeout=rd.timeout, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"RADDOSE-3D did not run: {e}") from e
        summary = tmp_path / "rd_Summary.csv"
        if proc.returncode != 0 or not summary.is_file():
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
            raise RuntimeError(f"RADDOSE-3D failed: {' '.join(tail) or proc.returncode}")
        rows = list(csv.reader(summary.read_text().splitlines()))
    head = [h.strip() for h in rows[0]]
    row = dict(zip(head, (v.strip() for v in rows[1]), strict=False))
    m = re.search(r"version is: (\S+)", proc.stdout)
    return row, (m.group(1) if m else "unknown")


def run(
    rd: Raddose3d, beam: Beam, crystal: Crystal, energy_kev: float, cell, width: float
) -> RaddoseDose:
    """Run RADDOSE-3D for a wedge of ``width`` degrees; raises RuntimeError on failure."""
    row, version = run_input(rd, input_text(beam, crystal, energy_kev, cell, width))
    per_s = 1e6 / NOMINAL_EXPOSURE  # MGy over the nominal exposure -> Gy/s
    return RaddoseDose(
        last_dwd=float(row["Last DWD"]) * per_s,
        exposed=float(row["AD-ExpRegion"]) * per_s,
        whole=float(row["AD-WC"]) * per_s,
        dwd=float(row["Average DWD"]) * per_s,
        max=float(row["Max Dose"]) * per_s,
        used_volume=float(row["Used Volume"]),
        version=version,
    )
