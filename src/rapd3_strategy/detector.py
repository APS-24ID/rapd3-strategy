"""Gaps between detector modules.

A DIALS ``.expt`` describes a hybrid-pixel detector as one panel without its mask, so the
module layout is looked up from the image size. Each entry gives, in pixels, a module's
width and the gap after it along the fast axis, then the same along the slow axis.
"""

from __future__ import annotations

import numpy as np

from .model import Panel

MODULE_LAYOUTS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (4148, 4362): (1028, 12, 512, 38),  # EIGER2 16M
    (3108, 3262): (1028, 12, 512, 38),  # EIGER2 9M
    (2068, 2162): (1028, 12, 512, 38),  # EIGER2 4M
    (1028, 1062): (1028, 12, 512, 38),  # EIGER2 1M
    (4150, 4371): (1030, 10, 514, 37),  # EIGER 16M (first generation)
    (3110, 3269): (1030, 10, 514, 37),  # EIGER 9M
    (2070, 2167): (1030, 10, 514, 37),  # EIGER 4M
    (1030, 1065): (1030, 10, 514, 37),  # EIGER 1M
    (2463, 2527): (487, 7, 195, 17),  # PILATUS 6M
    (1475, 1679): (487, 7, 195, 17),  # PILATUS 2M
}


def module_layout(panel: Panel) -> tuple[int, int, int, int] | None:
    if panel.image_px is None:
        return None
    return MODULE_LAYOUTS.get(tuple(panel.image_px))


def in_module(panel: Panel, u_mm: np.ndarray, v_mm: np.ndarray, margin_px: float) -> np.ndarray:
    """Whether points (mm from the panel's corner) fall on a module, ``margin_px`` inside
    its edges. Panels of unknown layout count as one module."""
    layout = module_layout(panel)
    if layout is None or panel.pixel_mm is None:
        return np.ones(len(u_mm), dtype=bool)
    mf, gf, ms, gs = layout
    x = u_mm / panel.pixel_mm[0]
    y = v_mm / panel.pixel_mm[1]
    fx = np.mod(x, mf + gf)
    fy = np.mod(y, ms + gs)
    return (
        (fx >= margin_px)
        & (fx <= mf - margin_px)
        & (fy >= margin_px)
        & (fy <= ms - margin_px)
        & (x <= panel.image_px[0])
        & (y <= panel.image_px[1])
    )


def layout_fits(image_px: tuple[int, int], layout: tuple[int, int, int, int]) -> bool:
    """Whether a whole number of modules and gaps makes up the image."""
    mf, gf, ms, gs = layout
    w, h = image_px
    return (w + gf) % (mf + gf) == 0 and (h + gs) % (ms + gs) == 0


def module_fraction(panel: Panel) -> float:
    """Fraction of the panel's area that is on a module."""
    layout = module_layout(panel)
    if layout is None:
        return 1.0
    mf, gf, ms, gs = layout
    w, h = panel.image_px
    nf, ns = (w + gf) // (mf + gf), (h + gs) // (ms + gs)
    return nf * mf * ns * ms / (w * h)
