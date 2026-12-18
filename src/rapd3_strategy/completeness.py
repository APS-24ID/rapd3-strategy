"""Completeness against start angle and rotation range."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reflections import Units

WIDTH_STEP = 0.5  # degrees between the ranges a sweep tabulates
NEED_STEP = 0.05  # degrees: resolution of the smallest range found
N_NEED = int(round(360.0 / NEED_STEP)) + 2


@dataclass(frozen=True)
class Sweep:
    """Completeness for each start angle and rotation range.

    ``curve[i, j]`` is the completeness of the range ``widths[j]`` from ``starts[i]``.
    ``min_range[i]`` is the smallest range from ``starts[i]`` that reaches
    ``effective_target`` (to 0.05 degrees). That is ``target`` when a full turn reaches
    it; otherwise (the blind region near the axis, or the detector, keeps some
    reflections out) it is ``target`` times the full-turn completeness.
    """

    starts: np.ndarray
    widths: np.ndarray
    curve: np.ndarray  # (n_starts, n_widths)
    min_range: np.ndarray  # (n_starts,)
    target: float
    effective_target: float
    n_unique: int
    max_completeness: float  # in a full turn

    @property
    def target_reached(self) -> bool:
        return self.effective_target >= self.target

    def at(self, start_index: int, width: float) -> float:
        j = int(np.searchsorted(self.widths, width - 1e-9))
        return float(self.curve[start_index, min(j, len(self.widths) - 1)])

    @property
    def best(self) -> int:
        """Index of the start needing the least rotation (the first, if several tie)."""
        return int(np.argmin(self.min_range))

    def index_of(self, start: float) -> int:
        step = 360.0 / len(self.starts)
        return int(round((start % 360.0) / step)) % len(self.starts)


def _prepare(uid, phi, margin):
    """Sort recordings by unique reflection, then by the latest start that still records
    them, and find for each the previous one of the same reflection."""
    b = (phi - margin) % 360.0
    order = np.argsort(uid * 512.0 + b)  # one key: by reflection, then angle
    uid, b, extra = uid[order], b[order], 2.0 * margin[order]
    if len(uid) == 0:
        return uid, b, extra, b
    first = np.r_[True, uid[1:] != uid[:-1]]
    last = np.r_[uid[1:] != uid[:-1], True]
    prev = np.empty_like(b)
    prev[1:] = b[:-1]
    prev[first] = b[last] - 360.0
    return uid, b, extra, prev


def sweep(
    uid: np.ndarray,
    phi: np.ndarray,
    margin: np.ndarray,
    uid_weight: np.ndarray,
    total: float,
    target: float,
    step: float = 1.0,
    chunk: int = 2_000_000,
    n_unique: int | None = None,
) -> Sweep:
    """Sweep start angles 0 <= s < 360 in steps of ``step`` degrees.

    A unique reflection is recorded in the range [s, s + w] when one of its recordings,
    at angle phi with edge margin m, has s <= phi - m and phi + m <= s + w. For each start
    only the first recording after it is used, so each recording owns the starts between
    the previous recording of the same reflection and itself: the work is one entry per
    unique reflection and start, however many symmetry mates there are. (With margins
    that differ between recordings, a later recording could occasionally finish sooner;
    ignoring that can only overstate the range needed, by a fraction of a degree.)
    """
    n_starts = int(round(360.0 / step))
    step = 360.0 / n_starts
    uid, b, extra, prev = _prepare(uid, phi, margin)
    lo = np.floor(prev / step).astype(np.int64) + 1
    hi = np.floor(b / step).astype(np.int64)
    count = np.maximum(hi - lo + 1, 0)
    w = uid_weight[uid]
    hist = np.zeros(n_starts * N_NEED)
    if len(count):
        ends = np.cumsum(count)
        cuts = np.searchsorted(ends, np.arange(chunk, ends[-1], chunk))
        for part in np.split(np.arange(len(uid)), cuts):
            c = count[part]
            if c.sum() == 0:
                continue
            rep = np.repeat(part, c)
            offset = np.arange(len(rep)) - np.repeat(np.cumsum(c) - c, c)
            i = lo[rep] + offset
            need = b[rep] - i * step + extra[rep]
            nbin = np.minimum(np.ceil(need / NEED_STEP - 1e-9).astype(np.int64), N_NEED - 1)
            flat = (i % n_starts) * N_NEED + nbin
            hist += np.bincount(flat, weights=w[rep], minlength=n_starts * N_NEED)
    cum = np.cumsum(hist.reshape(n_starts, N_NEED), axis=1)
    widths = np.arange(0.0, 360.0 + WIDTH_STEP / 2, WIDTH_STEP)
    cols = np.rint(widths / NEED_STEP).astype(int)
    curve = (cum[:, cols] / total).astype(np.float32)
    seen = np.unique(uid)
    max_completeness = float(uid_weight[seen].sum() / total)
    effective = target if max_completeness >= target else target * max_completeness
    reach = cum[:, : N_NEED - 1] >= effective * total * (1 - 1e-9)
    min_range = np.where(reach.any(axis=1), reach.argmax(axis=1) * NEED_STEP, np.inf)
    return Sweep(
        starts=np.arange(n_starts) * step,
        widths=widths,
        curve=curve,
        min_range=min_range,
        target=target,
        effective_target=effective,
        n_unique=int(round(total)) if n_unique is None else n_unique,
        max_completeness=max_completeness,
    )


def sweeps(units: Units, target: float, step: float = 1.0) -> tuple[Sweep, Sweep]:
    """Native and anomalous sweeps."""
    out = []
    for uid, w, total in (units.native(), units.anomalous()):
        n = int(round(total * units.scale))
        out.append(sweep(uid, units.obs_phi, units.obs_margin, w, total, target, step, n_unique=n))
    return out[0], out[1]


def evaluate(units: Units, start: float, width: float, shells: int = 10) -> dict:
    """Completeness, multiplicity and completeness by resolution shell for one range."""
    b = (units.obs_phi - units.obs_margin - start) % 360.0
    inside = b + 2 * units.obs_margin <= width + 1e-9
    n = units.n
    w = units.weight
    native = np.zeros(n, dtype=bool)
    native[units.obs_unit[inside]] = True
    halves = np.zeros((n, 2), dtype=bool)
    halves[units.obs_unit[inside], units.obs_half[inside]] = True
    n_halves = halves.sum(axis=1)
    pairs = n_halves >= units.halves
    multiplicity = float(np.bincount(units.obs_unit[inside], minlength=n) @ w / w.sum())

    def ratio(x, y, weights):
        den = float((y * weights).sum())
        return float((x * weights).sum()) / den if den else 0.0

    one = np.ones(n)
    s3 = units.s2**1.5
    edges = np.quantile(s3, np.linspace(0, 1, shells + 1))
    which = np.clip(np.searchsorted(edges, s3, side="right") - 1, 0, shells - 1)
    rows = []
    for k in range(shells):
        m = which == k
        if not m.any():
            continue
        rows.append(
            {
                "d_max": round(float(1 / np.sqrt(units.s2[m].min())), 2),
                "d_min": round(float(1 / np.sqrt(units.s2[m].max())), 2),
                "native": round(ratio(native[m], one[m], w[m]), 4),
                "anomalous": round(ratio(n_halves[m], units.halves[m], w[m]), 4),
            }
        )
    return {
        "start": round(float(start) % 360.0, 2),
        "range": round(float(width), 2),
        "native": round(ratio(native, one, w), 5),
        "anomalous": round(ratio(n_halves, units.halves, w), 5),
        "anomalous_pairs": round(ratio(pairs, one, w), 5),
        "multiplicity": round(multiplicity, 2),
        "shells": rows,
    }
