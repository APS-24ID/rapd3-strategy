"""The unique reflections a strategy is judged on, and their recordings.

A *unit* is one unique reflection with Friedel mates merged (native). It has one or two
*halves*: I+ and I- for an acentric reflection, one for a centric one. Anomalous
completeness counts halves; native completeness counts units.

Small problems are enumerated exactly. Large ones (big cells, high resolution, low
symmetry) are sampled: lattice points are drawn uniformly, so a unit is drawn with
probability proportional to its number of mates, and each drawn unit is weighted by one
over that number. The estimate is unbiased; with 10,000 units its standard error at 99%
completeness is about 0.1%.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Model
from .predict import Recording, lattice_points, observations
from .symmetry import Lattice

SEED = 20261218  # fixed, so a given input always gives the same answer


@dataclass(frozen=True)
class Units:
    weight: np.ndarray  # (n_units,)
    s2: np.ndarray  # (n_units,) 1/d**2
    halves: np.ndarray  # (n_units,) 1 or 2
    obs_unit: np.ndarray  # (n_obs,)
    obs_half: np.ndarray  # (n_obs,) 0 or 1
    obs_phi: np.ndarray
    obs_margin: np.ndarray
    obs_zeta: np.ndarray
    obs_lp: np.ndarray
    obs_qe: np.ndarray
    sampled: bool
    scale: float = 1.0  # unique reflections in the whole set per unit of weight

    @property
    def n(self) -> int:
        return len(self.weight)

    def native(self):
        """(uid, uid weights, total weight) with Friedel mates merged."""
        return self.obs_unit, self.weight, float(self.weight.sum())

    def anomalous(self):
        """(uid, uid weights, total weight) with I+ and I- apart."""
        w = np.repeat(self.weight, 2)
        return 2 * self.obs_unit + self.obs_half, w, float((self.weight * self.halves).sum())


def _keys(images: np.ndarray) -> np.ndarray:
    off = 1 << 19
    span = 1 << 20
    return ((images[..., 0] + off) * span + (images[..., 1] + off)) * span + images[..., 2] + off


def canonical(hkl: np.ndarray, ops, chunk: int = 50_000):
    """For each reflection: the key of its unit (Friedel mates merged) and its half."""
    k = np.asarray(ops, dtype=np.int64)
    native = np.empty(len(hkl), dtype=np.int64)
    half = np.empty(len(hkl), dtype=np.int8)
    for i in range(0, len(hkl), chunk):
        h = hkl[i : i + chunk].astype(np.int64)
        plus = _keys(np.einsum("gij,nj->gni", k, h)).max(axis=0)
        minus = _keys(np.einsum("gij,nj->gni", k, -h)).max(axis=0)
        native[i : i + chunk] = np.maximum(plus, minus)
        half[i : i + chunk] = plus < minus
    return native, half


def expected_lattice_points(lattice: Lattice, d_min: float, d_max: float = 0.0) -> float:
    volume = abs(np.linalg.det(lattice.primitive))
    s_low = 1.0 / d_max if d_max > 0 else 0.0
    return 4.0 / 3.0 * np.pi * ((1.0 / d_min) ** 3 - s_low**3) * volume


class Enumerated:
    """Every lattice point in the resolution range and its recordings, shared by every
    symmetry tried."""

    def __init__(self, model: Model, lattice: Lattice, d_min, d_max, rec: Recording):
        self.hkl, self.s2 = lattice_points(lattice, d_min, d_max=d_max)
        self.obs = observations(model, lattice, self.hkl, rec)
        self.s2_range = (1.0 / d_max**2 if d_max > 0 else 0.0, 1.0 / d_min**2)

    def units(self, ops) -> Units:
        key, half = canonical(self.hkl, ops)
        keys, unit = np.unique(key, return_inverse=True)
        unit = unit.ravel()
        s2 = np.bincount(unit, weights=self.s2) / np.bincount(unit)
        inside = (s2 <= self.s2_range[1]) & (s2 > self.s2_range[0])
        remap = np.full(len(keys), -1)
        remap[inside] = np.arange(int(inside.sum()))
        unit = remap[unit]
        n = int(inside.sum())
        halves = np.ones(n, dtype=np.int64)
        has_minus = unit[(half == 1) & (unit >= 0)]
        halves[np.unique(has_minus)] = 2
        ou = unit[self.obs.index]
        keep = ou >= 0
        return Units(
            weight=np.ones(n),
            s2=s2[inside],
            halves=halves,
            obs_unit=ou[keep],
            obs_half=half[self.obs.index][keep].astype(np.int64),
            obs_phi=self.obs.phi[keep],
            obs_margin=self.obs.margin[keep],
            obs_zeta=self.obs.zeta[keep],
            obs_lp=self.obs.lp[keep],
            obs_qe=self.obs.qe[keep],
            sampled=False,
        )


def sampled_units(
    model: Model,
    lattice: Lattice,
    ops,
    d_min: float,
    d_max: float,
    rec: Recording,
    n_units: int,
) -> Units:
    """Draw ``n_units`` units by drawing lattice points uniformly, and find their mates."""
    rng = np.random.default_rng(SEED)
    hi = 1.0 / d_min**2
    lo = 1.0 / d_max**2 if d_max > 0 else 0.0
    hmax = np.floor(np.linalg.norm(lattice.primitive, axis=1) / d_min).astype(int)
    drawn, drawn_s2 = [], []
    count = 0
    while count < n_units:
        h = rng.integers(-hmax, hmax + 1, size=(4 * n_units, 3))
        r = h @ lattice.reciprocal.T
        s2 = np.einsum("ij,ij->i", r, r)
        ok = (s2 <= hi) & (s2 > lo)
        drawn.append(h[ok])
        drawn_s2.append(s2[ok])
        count += int(ok.sum())
    h = np.concatenate(drawn)[:n_units].astype(np.int64)
    s2 = np.concatenate(drawn_s2)[:n_units]
    k = np.asarray(ops, dtype=np.int64)
    g = len(k)
    plus = np.einsum("gij,nj->ngi", k, h)  # (n, g, 3)
    minus = -plus
    members = np.concatenate([plus, minus], axis=1).reshape(-1, 3)  # (n * 2g, 3)
    unit = np.repeat(np.arange(n_units), 2 * g)
    half = np.tile(np.r_[np.zeros(g, np.int64), np.ones(g, np.int64)], n_units)
    keys = _keys(members)
    # A centric unit's -h images are among its +h images: they are all the I+ half.
    plus_keys = keys.reshape(n_units, 2, g)[:, 0, :]
    minus_keys = keys.reshape(n_units, 2, g)[:, 1, :]
    centric = (minus_keys[:, :, None] == plus_keys[:, None, :]).any(axis=(1, 2))
    half[np.repeat(centric, 2 * g)] = 0
    # Keep each distinct mate once.
    pair = np.stack([unit, keys], axis=1)
    _, first = np.unique(pair, axis=0, return_index=True)
    first.sort()
    members, unit, half = members[first], unit[first], half[first]
    orbit = np.bincount(unit, minlength=n_units)
    obs = observations(model, lattice, members, rec)
    # Each drawn lattice point stands for (all points in range) / (points drawn) of them.
    scale = expected_lattice_points(lattice, d_min, d_max) / n_units
    return Units(
        weight=1.0 / orbit,
        s2=s2,
        halves=np.where(centric, 1, 2),
        obs_unit=unit[obs.index],
        obs_half=half[obs.index],
        obs_phi=obs.phi,
        obs_margin=obs.margin,
        obs_zeta=obs.zeta,
        obs_lp=obs.lp,
        obs_qe=obs.qe,
        sampled=True,
        scale=scale,
    )
