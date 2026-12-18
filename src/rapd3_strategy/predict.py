"""Predict where in a rotation each reflection is recorded."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Model
from .symmetry import Lattice


def lattice_points(lattice: Lattice, d_min: float, margin: float = 0.05):
    """Primitive Miller indices (n, 3), without 000, out to a little beyond ``d_min``.

    The margin (relative, in 1/d) makes sure every symmetry mate of a reflection inside
    ``d_min`` is in the list, even when the cell only nearly has the symmetry or a mate
    falls on the other side of ``d_min`` by rounding. Returns the indices and 1/d**2.
    """
    limit = (1.0 + margin) / d_min
    lengths = np.linalg.norm(lattice.primitive, axis=1)
    hmax = np.floor(lengths * limit).astype(int)
    grids = np.meshgrid(*(np.arange(-m, m + 1) for m in hmax), indexing="ij")
    hkl = np.stack([g.ravel() for g in grids], axis=1)
    r = hkl @ lattice.reciprocal.T
    s2 = np.einsum("ij,ij->i", r, r)
    keep = (s2 <= limit**2) & (s2 > 0)
    return hkl[keep], s2[keep]


@dataclass(frozen=True)
class Observations:
    """Each recorded reflection: its row in the lattice-point list and its angle."""

    index: np.ndarray  # into the list of lattice points
    phi: np.ndarray  # degrees, 0 <= phi < 360


def _hits_detector(model: Model, s1: np.ndarray) -> np.ndarray:
    hit = np.zeros(len(s1), dtype=bool)
    for p in model.panels:
        n = np.cross(p.fast, p.slow)
        denom = s1 @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (p.origin @ n) / denom
            pts = t[:, None] * s1 - p.origin
        u, v = pts @ p.fast, pts @ p.slow
        hit |= (t > 0) & (u >= 0) & (u <= p.size_mm[0]) & (v >= 0) & (v <= p.size_mm[1])
    return hit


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
    model: Model, lattice: Lattice, hkl: np.ndarray, ideal_detector: bool = False
) -> Observations:
    """Every recording of every reflection in a full turn of the scanning axis.

    With ``ideal_detector`` every diffracted beam counts; otherwise only those that meet
    a detector panel (gaps between modules inside a panel are not modelled).
    """
    phis = rotation_angles(model, lattice, hkl)
    idx = np.repeat(np.arange(len(hkl)), 2)
    phi = phis.ravel()
    ok = ~np.isnan(phi)
    idx, phi = idx[ok], phi[ok]
    if not ideal_detector:
        s1 = diffracted_beams(model, lattice, hkl[idx], phi)
        hit = _hits_detector(model, s1)
        idx, phi = idx[hit], phi[hit]
    return Observations(idx, phi)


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
