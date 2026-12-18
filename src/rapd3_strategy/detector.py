"""Gaps between detector modules.

A DIALS ``.expt`` describes a hybrid-pixel detector as one panel without its mask, so the
module layout is worked out from the pixel size and the image size: a detector of a family
is a whole number of its modules, with fixed gaps between them. This is how dxtbx finds
the gaps too. It covers every model of each family (EIGER 500K to 16M, PILATUS 100K to
6M, PILATUS4 1M and 4M) and their CdTe versions; the single-pixel gap down the middle of a
PILATUS4 CdTe module is left out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Panel


@dataclass(frozen=True)
class Family:
    name: str
    pixel_mm: float
    module_fast: int  # pixels
    gap_fast: int
    module_slow: int
    gap_slow: int

    def tiles(self, image_px: tuple[int, int]) -> bool:
        """Whether a whole number of modules and gaps makes up the image."""
        w, h = image_px
        return (w + self.gap_fast) % (self.module_fast + self.gap_fast) == 0 and (
            h + self.gap_slow
        ) % (self.module_slow + self.gap_slow) == 0

    def modules(self, image_px: tuple[int, int]) -> tuple[int, int]:
        w, h = image_px
        return (
            (w + self.gap_fast) // (self.module_fast + self.gap_fast),
            (h + self.gap_slow) // (self.module_slow + self.gap_slow),
        )


# Module sizes and gaps: dxtbx's FormatPilatusHelpers for EIGER and PILATUS (also PILATUS2
# and PILATUS3), DECTRIS's technical specifications for PILATUS4.
FAMILIES = (
    Family("EIGER2", 0.075, 1028, 12, 512, 38),
    Family("EIGER", 0.075, 1030, 10, 514, 37),
    Family("PILATUS", 0.172, 487, 7, 195, 17),
    Family("PILATUS4", 0.150, 513, 7, 255, 20),
)


def family_of(panel: Panel) -> Family | None:
    """The detector family the panel is a whole number of modules of, if any."""
    if panel.image_px is None or panel.pixel_mm is None:
        return None
    size = (int(panel.image_px[0]), int(panel.image_px[1]))
    for family in FAMILIES:
        if all(abs(p - family.pixel_mm) < 0.001 for p in panel.pixel_mm) and family.tiles(size):
            return family
    return None


def module_layout(panel: Panel) -> tuple[int, int, int, int] | None:
    f = family_of(panel)
    return None if f is None else (f.module_fast, f.gap_fast, f.module_slow, f.gap_slow)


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


def module_fraction(panel: Panel) -> float:
    """Fraction of the panel's area that is on a module."""
    layout = module_layout(panel)
    if layout is None:
        return 1.0
    mf, gf, ms, gs = layout
    w, h = panel.image_px
    nf, ns = (w + gf) // (mf + gf), (h + gs) // (ms + gs)
    return nf * mf * ns * ms / (w * h)
