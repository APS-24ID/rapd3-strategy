"""Predict where in a rotation each reflection is recorded."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .detector import in_module
from .model import Model
from .symmetry import Lattice


def lattice_points(lattice: Lattice, d_min: float, margin: float = 0.05, d_max: float = 0.0):
    """Primitive Miller indices (n, 3), without 000, from ``d_max`` (0: no limit) out to a
    little beyond ``d_min``.

    The margin (relative, in 1/d) makes sure every symmetry mate of a reflection inside
    the range is in the list, even when the cell only nearly has the symmetry or a mate
    falls on the other side of a limit by rounding. Returns the indices and 1/d**2.
    """
    limit = (1.0 + margin) / d_min
    low = (1.0 - margin) / d_max if d_max > 0 else 0.0
    lengths = np.linalg.norm(lattice.primitive, axis=1)
    hmax = np.floor(lengths * limit).astype(int)
    kk, ll = np.meshgrid(
        np.arange(-hmax[1], hmax[1] + 1), np.arange(-hmax[2], hmax[2] + 1), indexing="ij"
    )
    kk, ll = kk.ravel(), ll.ravel()
    parts, s2s = [], []
    for h in range(-hmax[0], hmax[0] + 1):
        hkl = np.stack([np.full_like(kk, h), kk, ll], axis=1)
        r = hkl @ lattice.reciprocal.T
        s2 = np.einsum("ij,ij->i", r, r)
        keep = (s2 <= limit**2) & (s2 > max(low**2, 0.0)) & (s2 > 0)
        parts.append(hkl[keep])
        s2s.append(s2[keep])
    return np.concatenate(parts), np.concatenate(s2s)


@dataclass(frozen=True)
class Recording:
    """What counts as a recorded reflection.

    - ``ideal_detector``: every diffracted beam is recorded, wherever it goes;
    - ``gaps``: beams falling in the gaps between detector modules, or within
      ``gap_margin_px`` of a module's edge, are lost;
    - ``min_zeta``: reflections passing the Ewald sphere nearly along the rotation axis
      (|zeta| below this) are lost. Off by default: mxi's reductions keep them (1.4% of
      the insulin observations to 2 Å have |zeta| < 0.05), although its integration
      option of that name suggests otherwise;
    - ``least_measured``: a reflection counts in a range only when at least this fraction
      of its rocking curve (Gaussian, sigma ``sigma_m``/|zeta| degrees) is inside it.
    """

    ideal_detector: bool = False
    gaps: bool = True
    gap_margin_px: float = 2.0
    min_zeta: float = 0.0
    sigma_m: float = 0.1
    least_measured: float = 0.6

    @classmethod
    def ideal(cls) -> Recording:
        return cls(ideal_detector=True, gaps=False, min_zeta=0.0, least_measured=0.5)

    @property
    def edge_sigmas(self) -> float:
        """How far inside a range, in sigmas of its rocking curve, a centroid must be."""
        if self.least_measured <= 0.5:
            return 0.0
        return NormalDist().inv_cdf(min(self.least_measured, 0.9999))


@dataclass(frozen=True)
class Observations:
    """Each recording of a reflection: its row in the list of reflections, its angle, and
    how far inside a range its centroid must be to count (degrees)."""

    index: np.ndarray
    phi: np.ndarray  # degrees, 0 <= phi < 360
    margin: np.ndarray
    zeta: np.ndarray  # |zeta|
    lp: np.ndarray  # DIALS's lp correction
    qe: np.ndarray  # detector efficiency


def _hits_detector(model: Model, s1: np.ndarray, rec: Recording) -> np.ndarray:
    hit = np.zeros(len(s1), dtype=bool)
    for p in model.panels:
        n = p.normal
        denom = s1 @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (p.origin @ n) / denom
            pts = t[:, None] * s1 - p.origin
        u, v = pts @ p.fast, pts @ p.slow
        on = (t > 0) & (u >= 0) & (u <= p.size_mm[0]) & (v >= 0) & (v <= p.size_mm[1])
        if rec.gaps and on.any():
            on[on] = in_module(p, u[on], v[on], rec.gap_margin_px)
        hit |= on
    return hit


def zeta(model: Model, s1: np.ndarray) -> np.ndarray:
    """DIALS's zeta: the sine of the angle at which each reflection crosses the sphere,
    seen along the rotation axis; small near the axis."""
    m2 = model.setting_rotation @ model.axis
    s0 = model.s0
    c = np.cross(s1, s0) @ m2
    return c / (np.linalg.norm(s1, axis=1) * np.linalg.norm(s0))


def lp_factor(model: Model, s1: np.ndarray) -> np.ndarray:
    """DIALS's ``lp`` column: the factor that corrects a raw intensity for the Lorentz
    factor and polarisation, I_corrected = I_raw * lp / qe. Small near the rotation axis."""
    s1n = s1 / np.linalg.norm(s1, axis=1)[:, None]
    s0n = model.s0 / np.linalg.norm(model.s0)
    pn = model.polarization_normal / np.linalg.norm(model.polarization_normal)
    pf = model.polarization_fraction
    p1 = (s1n @ pn) ** 2
    p3 = (s1n @ s0n) ** 2
    polarization = (1.0 - 2.0 * pf) * (1.0 - p1) + pf * (1.0 + p3)
    return np.abs(zeta(model, s1)) / polarization


def detector_efficiency(model: Model, s1: np.ndarray) -> np.ndarray:
    """DIALS's ``qe`` column: the fraction of photons the sensor stops, for its thickness
    along each beam's path; 1 where the sensor is not described."""
    p = model.panels[0]
    if p.thickness_mm is None or p.mu is None:
        return np.ones(len(s1))
    cos_a = np.abs(s1 @ p.normal) / np.linalg.norm(s1, axis=1)
    return 1.0 - np.exp(-p.mu * p.thickness_mm / cos_a)


def rotation_angles(model: Model, lattice: Lattice, hkl: np.ndarray) -> np.ndarray:
    """The two goniometer angles (n, 2), in degrees, where each reflection is in diffracting
    position; NaN where it never is (the blind region near the axis, or beyond 2/lambda)."""
    r0 = (model.fixed_rotation @ lattice.reciprocal @ hkl.T).T
    e = model.axis
    s0 = model.setting_rotation.T @ model.s0
    r_par = r0 @ e
    a = (s0 @ e) * r_par
    b = r0 @ s0 - a
    c = np.cross(e, r0) @ s0
    d = -0.5 * np.einsum("ij,ij->i", r0, r0) - a
    rho = np.hypot(b, c)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = d / rho
        delta = np.arccos(np.where(np.abs(x) <= 1.0, x, np.nan))
    base = np.arctan2(c, b)
    return np.degrees(np.stack([base + delta, base - delta], axis=1)) % 360.0


def diffracted_beams(model: Model, lattice: Lattice, hkl: np.ndarray, phi: np.ndarray):
    """s1 vectors for reflections at angles ``phi`` (degrees), shape (n, 3)."""
    r0 = (model.fixed_rotation @ lattice.reciprocal @ hkl.T).T
    e = model.axis
    t = np.radians(phi)[:, None]
    rot = r0 * np.cos(t) + np.cross(e, r0) * np.sin(t) + np.outer(r0 @ e, e) * (1.0 - np.cos(t))
    return model.s0 + rot @ model.setting_rotation.T


def observations(
    model: Model, lattice: Lattice, hkl: np.ndarray, rec: Recording | None = None
) -> Observations:
    """Every recording of every reflection in a full turn of the scanning axis."""
    rec = rec or Recording()
    phis = rotation_angles(model, lattice, hkl)
    idx = np.repeat(np.arange(len(hkl)), 2)
    phi = phis.ravel()
    ok = ~np.isnan(phi)
    idx, phi = idx[ok], phi[ok]
    s1 = diffracted_beams(model, lattice, hkl[idx], phi)
    z = np.abs(zeta(model, s1))
    keep = z >= rec.min_zeta
    if not rec.ideal_detector:
        keep &= _hits_detector(model, s1, rec)
    idx, phi, z, s1 = idx[keep], phi[keep], z[keep], s1[keep]
    if rec.edge_sigmas > 0:
        with np.errstate(divide="ignore"):
            margin = np.minimum(rec.edge_sigmas * rec.sigma_m / z, 180.0)
    else:
        margin = np.zeros_like(phi)
    return Observations(idx, phi, margin, z, lp_factor(model, s1), detector_efficiency(model, s1))


def detector_resolution(model: Model, samples: int = 64) -> tuple[float, float]:
    """Resolution (Å) at the detector's edge: (worst point on the border, best corner).

    The first is the resolution of the largest circle about the beam the detector holds,
    when the beam is inside it; the second the furthest a reflection can be recorded.
    """
    ds = []
    lam = model.wavelength
    for p in model.panels:
        t = np.linspace(0.0, 1.0, samples)
        w, h = p.size_mm
        border = np.concatenate(
            [
                np.stack([t * w, np.zeros_like(t)], 1),
                np.stack([t * w, np.full_like(t, h)], 1),
                np.stack([np.zeros_like(t), t * h], 1),
                np.stack([np.full_like(t, w), t * h], 1),
            ]
        )
        pts = p.origin + border[:, :1] * p.fast + border[:, 1:] * p.slow
        s1 = pts / np.linalg.norm(pts, axis=1)[:, None] / lam
        ds.append(1.0 / np.linalg.norm(s1 - model.s0, axis=1))
    d = np.concatenate(ds)
    return float(d.max()), float(d.min())
