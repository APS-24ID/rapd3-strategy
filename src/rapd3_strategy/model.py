"""The experimental model a strategy starts from: crystal, beam, goniometer and detector.

The frame and conventions are those of DIALS (dxtbx). The beam travels along ``s0``; a
reciprocal-lattice vector of Miller index h, at goniometer angle phi, is

    r(phi) = S @ R(axis, phi) @ F @ A @ h

where ``A`` is the crystal's reciprocal-space matrix at the goniometer datum, ``F`` the
fixed rotation (axes inside the scanning one), ``S`` the setting rotation (axes outside it)
and ``R`` a right-handed rotation about the scanning axis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import gemmi
import numpy as np


def rotation(axis, angle_deg: float) -> np.ndarray:
    """Right-handed rotation matrix about ``axis`` by ``angle_deg`` degrees."""
    e = np.asarray(axis, dtype=float)
    e = e / np.linalg.norm(e)
    t = np.radians(angle_deg)
    k = np.array([[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]])
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)


@dataclass(frozen=True)
class Panel:
    """A flat detector panel: its corner, unit fast and slow axes (lab frame), size in mm.

    ``pixel_mm`` and ``image_px`` (fast, slow) are known for panels read from a file; they
    locate the gaps between detector modules.
    """

    origin: np.ndarray
    fast: np.ndarray
    slow: np.ndarray
    size_mm: tuple[float, float]
    pixel_mm: tuple[float, float] | None = None
    image_px: tuple[int, int] | None = None
    thickness_mm: float | None = None  # sensor
    mu: float | None = None  # sensor's linear attenuation coefficient, 1/mm

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.fast, self.slow)


@dataclass(frozen=True)
class Model:
    """Everything the geometry stage needs from an indexed snapshot."""

    real_space: np.ndarray  # rows a, b, c in Å, lab frame at the goniometer datum
    hall_symbol: str
    wavelength: float  # Å
    s0: np.ndarray  # incident beam vector, length 1/wavelength
    axis: np.ndarray  # unit scanning axis
    fixed_rotation: np.ndarray
    setting_rotation: np.ndarray
    panels: tuple[Panel, ...]
    scan_start: float = 0.0  # degrees: where the snapshot started
    scan_width: float = 0.0  # degrees covered by the snapshot
    scan_step: float = 0.0  # degrees per image of the snapshot
    sigma_m: float | None = None  # degrees: DIALS's mosaicity, when the file has a profile
    polarization_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    polarization_fraction: float = 0.999

    @property
    def distance(self) -> float:
        """Distance (mm) from the sample to the plane of the first panel."""
        p = self.panels[0]
        return float(abs(p.origin @ p.normal))

    def with_distance(self, distance: float) -> Model:
        """The same model with the detector moved along its normal to ``distance`` mm."""
        p0 = self.panels[0]
        n = p0.normal if p0.origin @ p0.normal > 0 else -p0.normal
        shift = (distance - self.distance) * n
        panels = tuple(replace(p, origin=p.origin + shift) for p in self.panels)
        return replace(self, panels=panels)

    @property
    def orientation(self) -> np.ndarray:
        """The rotation part of the real-space matrix (polar decomposition)."""
        u, _, vt = np.linalg.svd(self.real_space.T)
        return u @ vt

    @property
    def reciprocal(self) -> np.ndarray:
        """The A matrix: columns a*, b*, c* in 1/Å."""
        return np.linalg.inv(self.real_space)

    @property
    def cell(self) -> tuple[float, float, float, float, float, float]:
        a, b, c = self.real_space

        def angle(u, v):
            return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))

        lengths = [float(np.linalg.norm(v)) for v in (a, b, c)]
        return (*lengths, angle(b, c), angle(a, c), angle(a, b))

    @property
    def space_group(self) -> str:
        ops = gemmi.symops_from_hall(self.hall_symbol)
        sg = gemmi.find_spacegroup_by_ops(ops)
        return sg.xhm() if sg is not None else f"Hall '{self.hall_symbol.strip()}'"


def _vec(v) -> np.ndarray:
    return np.asarray(v, dtype=float)


def _goniometer(g: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "axes" in g:  # multi-axis goniometer, innermost axis first
        axes, angles, k = g["axes"], g["angles"], g["scan_axis"]
        fixed = np.eye(3)
        for i in range(k):
            fixed = rotation(axes[i], angles[i]) @ fixed
        setting = np.eye(3)
        for i in range(k + 1, len(axes)):
            setting = rotation(axes[i], angles[i]) @ setting
        axis = _vec(axes[k])
    else:
        axis = _vec(g["rotation_axis"])
        fixed = _vec(g.get("fixed_rotation", np.eye(3).ravel())).reshape(3, 3)
        setting = _vec(g.get("setting_rotation", np.eye(3).ravel())).reshape(3, 3)
    return axis / np.linalg.norm(axis), fixed, setting


def _panels(det: dict) -> tuple[Panel, ...]:
    """Panels in the lab frame, composing any hierarchy of local frames."""
    raw = det["panels"]

    def frame(node):
        f, s = _vec(node["fast_axis"]), _vec(node["slow_axis"])
        f, s = f / np.linalg.norm(f), s / np.linalg.norm(s)
        return _vec(node["origin"]), f, s, np.cross(f, s)

    def to_lab(parent, node):
        po, pf, ps, pn = parent
        o, f, s, n = frame(node)
        basis = np.column_stack([pf, ps, pn])
        return po + basis @ o, basis @ f, basis @ s, basis @ n

    out: list[Panel] = []

    def walk(node, parent):
        here = to_lab(parent, node) if parent is not None else frame(node)
        for child in node.get("children", []):
            if "panel" in child:
                p = raw[child["panel"]]
                o, f, s, _ = to_lab(here, p)
                out.append(_panel(p, o, f, s))
            else:
                walk(child, here)

    if "hierarchy" in det:
        walk(det["hierarchy"], None)
    else:
        for p in raw:
            o, f, s, _ = frame(p)
            out.append(_panel(p, o, f, s))
    return tuple(out)


def _panel(p: dict, origin, fast, slow) -> Panel:
    px = (float(p["pixel_size"][0]), float(p["pixel_size"][1]))
    image = (int(p["image_size"][0]), int(p["image_size"][1]))
    size = (image[0] * px[0], image[1] * px[1])
    thickness = p.get("thickness") or None
    mu = p.get("mu") or None
    return Panel(origin, fast, slow, size, px, image, thickness, mu)


def read_expt(path: str | Path, experiment: int = 0) -> Model:
    """Read one experiment of a DIALS experiment list (``.expt``, JSON)."""
    return _experiment(json.loads(Path(path).read_text()), experiment)


def read_experiments(path: str | Path) -> list[Model]:
    """Read every experiment of a DIALS experiment list (one per wedge)."""
    doc = json.loads(Path(path).read_text())
    return [_experiment(doc, i) for i in range(len(doc["experiment"]))]


def _experiment(doc: dict, experiment: int) -> Model:
    exp = doc["experiment"][experiment]
    crystal = doc["crystal"][exp["crystal"]]
    beam = doc["beam"][exp["beam"]]
    real = np.array([crystal[k] for k in ("real_space_a", "real_space_b", "real_space_c")], float)
    direction = _vec(beam["direction"])
    wavelength = float(beam["wavelength"])
    s0 = -direction / np.linalg.norm(direction) / wavelength
    axis, fixed, setting = _goniometer(doc["goniometer"][exp["goniometer"]])
    panels = _panels(doc["detector"][exp["detector"]])
    start = width = step = 0.0
    if exp.get("scan") is not None and doc.get("scan"):
        scan = doc["scan"][exp["scan"]]
        osc = scan.get("oscillation")
        if osc is None:
            osc = scan["properties"]["oscillation"]
            # A scan of one image has one angle; dxtbx then gives the image's width as well.
            widths = scan["properties"].get("oscillation_width")
            step = osc[1] - osc[0] if len(osc) > 1 else widths[0] if widths else 0.0
            osc = (osc[0], step)
        first, last = scan["image_range"]
        start, step = float(osc[0]), float(osc[1])
        width = step * (last - first + 1)
    sigma_m = None
    if exp.get("profile") is not None and doc.get("profile"):
        sigma_m = doc["profile"][exp["profile"]].get("sigma_m")
    return Model(
        real_space=real,
        hall_symbol=crystal["space_group_hall_symbol"],
        wavelength=wavelength,
        s0=s0,
        axis=axis,
        fixed_rotation=fixed,
        setting_rotation=setting,
        panels=panels,
        scan_start=start,
        scan_width=width,
        scan_step=step,
        sigma_m=sigma_m,
        polarization_normal=_vec(beam.get("polarization_normal", [0.0, 1.0, 0.0])),
        polarization_fraction=float(beam.get("polarization_fraction", 0.999)),
    )


def model_from_cell(
    cell: tuple[float, float, float, float, float, float],
    space_group: str,
    orientation: np.ndarray | None = None,
    wavelength: float = 1.0,
    distance: float = 200.0,
    detector_size: float = 310.0,
) -> Model:
    """A model built from a known cell and orientation, in the frame NE-CAT uses.

    The cell is placed in the standard orthogonal frame (a along x, b in the xy plane) and
    then turned by ``orientation``. The beam travels along -z, the spindle is +x, and a
    square detector of side ``detector_size`` mm faces the beam at ``distance`` mm.
    """
    uc = gemmi.UnitCell(*cell)
    orth = np.array(uc.orth.mat.tolist())  # columns a, b, c
    u = np.eye(3) if orientation is None else np.asarray(orientation, float)
    real = (u @ orth).T
    sg = gemmi.SpaceGroup(space_group)
    half = detector_size / 2.0
    panel = Panel(
        origin=np.array([-half, half, -distance]),
        fast=np.array([1.0, 0.0, 0.0]),
        slow=np.array([0.0, -1.0, 0.0]),
        size_mm=(detector_size, detector_size),
    )
    return Model(
        real_space=real,
        hall_symbol=sg.hall,
        wavelength=wavelength,
        s0=np.array([0.0, 0.0, -1.0 / wavelength]),
        axis=np.array([1.0, 0.0, 0.0]),
        fixed_rotation=np.eye(3),
        setting_rotation=np.eye(3),
        panels=(panel,),
    )
