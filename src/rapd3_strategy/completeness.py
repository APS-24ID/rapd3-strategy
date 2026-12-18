"""Completeness against start angle and rotation range."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .predict import Observations


def unique_index(
    hkl: np.ndarray,
    ops,
    anomalous: bool,
    s2: np.ndarray | None = None,
    s2_max: float = np.inf,
) -> tuple[np.ndarray, int]:
    """Map each reflection to its symmetry-unique reflection.

    ``ops`` are the proper rotations of the point group, on the same Miller indices as
    ``hkl``. Without ``anomalous``, Friedel mates are merged too. With ``s2`` (1/d**2 of
    each reflection), a unique reflection is kept when the mean 1/d**2 of its mates is
    at most ``s2_max``, so all mates are in or out together. Returns, for each row of
    ``hkl``, an id in 0..n-1 (-1 if left out), and n.
    """
    k = np.asarray(ops, dtype=np.int64)
    if not anomalous:
        k = np.concatenate([k, -k])
    images = np.einsum("gij,nj->gni", k, hkl.astype(np.int64))
    off = int(np.abs(images).max()) + 1
    span = 2 * off + 1
    keys = ((images[..., 0] + off) * span + (images[..., 1] + off)) * span + images[..., 2] + off
    canonical = keys.max(axis=0)
    _, ids = np.unique(canonical, return_inverse=True)
    ids = ids.ravel()
    if s2 is not None:
        mean = np.bincount(ids, weights=s2) / np.bincount(ids)
        inside = mean <= s2_max
        remap = np.full(len(inside), -1)
        remap[inside] = np.arange(int(inside.sum()))
        ids = remap[ids]
    return ids, int(ids.max()) + 1 if len(ids) else 0


WIDTH_STEP = 0.5  # degrees between the ranges a sweep tabulates


@dataclass(frozen=True)
class Sweep:
    """Completeness for each start angle and rotation range.

    ``curve[i, j]`` is the completeness of the range ``widths[j]`` from ``starts[i]``.
    ``min_range[i]`` is the smallest range from ``starts[i]`` that reaches
    ``effective_target``, exact rather than on the grid of widths. That is ``target``
    when a full turn reaches it; otherwise (the blind region near the axis, or the
    detector, keeps some reflections out) it is ``target`` times the full-turn
    completeness.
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


def sweep(
    obs: Observations, ids: np.ndarray, n_unique: int, target: float, step: float = 1.0
) -> Sweep:
    """Sweep start angles 0 <= s < 360 in steps of ``step`` degrees.

    A unique reflection counts as recorded in a range when any of its symmetry mates
    reaches diffracting position inside it, on the detector.
    """
    uid = ids[obs.index]
    inside = uid >= 0
    uid, phi = uid[inside], obs.phi[inside]
    order = np.argsort(uid, kind="stable")
    uid, phi = uid[order], phi[order]
    seen, first = np.unique(uid, return_index=True)
    starts = np.arange(0.0, 360.0, step)
    widths = np.arange(0.0, 360.0 + WIDTH_STEP / 2, WIDTH_STEP)
    curve = np.zeros((len(starts), len(widths)), dtype=np.float32)
    min_range = np.full(len(starts), np.inf)
    max_completeness = len(seen) / n_unique if n_unique else 0.0
    effective = target if max_completeness >= target else target * max_completeness
    k = int(np.ceil(effective * n_unique - 1e-9))
    need = np.full(n_unique, np.inf)
    for i, s in enumerate(starts):
        need[:] = np.inf
        if len(phi):
            need[seen] = np.minimum.reduceat((phi - s) % 360.0, first)
        need.sort()
        curve[i] = np.searchsorted(need, widths, side="right") / n_unique
        if 0 < k <= n_unique:
            min_range[i] = need[k - 1]
        elif k <= 0:
            min_range[i] = 0.0
    return Sweep(
        starts=starts,
        widths=widths,
        curve=curve,
        min_range=min_range,
        target=target,
        effective_target=effective,
        n_unique=n_unique,
        max_completeness=max_completeness,
    )
