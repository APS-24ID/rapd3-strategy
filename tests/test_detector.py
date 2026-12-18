import numpy as np
import pytest

from rapd3_strategy.detector import FAMILIES, family_of, module_fraction
from rapd3_strategy.model import Panel

# Image sizes (fast, slow) of the models, with their modules across and down.
MODELS = {
    "EIGER2": {
        "500K": ((1028, 512), (1, 1)),
        "1M": ((1028, 1062), (1, 2)),
        "4M": ((2068, 2162), (2, 4)),
        "9M": ((3108, 3262), (3, 6)),
        "16M": ((4148, 4362), (4, 8)),
    },
    "EIGER": {
        "500K": ((1030, 514), (1, 1)),
        "1M": ((1030, 1065), (1, 2)),
        "4M": ((2070, 2167), (2, 4)),
        "9M": ((3110, 3269), (3, 6)),
        "16M": ((4150, 4371), (4, 8)),
    },
    "PILATUS": {
        "100K": ((487, 195), (1, 1)),
        "200K": ((487, 407), (1, 2)),
        "300K": ((487, 619), (1, 3)),
        "300K-W": ((1475, 195), (3, 1)),
        "1M": ((981, 1043), (2, 5)),
        "2M": ((1475, 1679), (3, 8)),
        "6M": ((2463, 2527), (5, 12)),
    },
    "PILATUS4": {
        "1M": ((1033, 1080), (2, 4)),
        "4M": ((2073, 2180), (4, 8)),
    },
}


def _panel(pixel_mm, size):
    return Panel(
        origin=np.array([0.0, 0.0, -100.0]),
        fast=np.array([1.0, 0.0, 0.0]),
        slow=np.array([0.0, 1.0, 0.0]),
        size_mm=(pixel_mm * size[0], pixel_mm * size[1]),
        pixel_mm=(pixel_mm, pixel_mm),
        image_px=size,
    )


@pytest.mark.parametrize(
    ("family", "model"), [(f, m) for f, models in MODELS.items() for m in models]
)
def test_every_model_is_recognised(family, model):
    size, modules = MODELS[family][model]
    pixel = next(f.pixel_mm for f in FAMILIES if f.name == family)
    found = family_of(_panel(pixel, size))
    assert found is not None and found.name == family
    assert found.modules(size) == modules
    assert 0.85 < module_fraction(_panel(pixel, size)) <= 1.0


@pytest.mark.parametrize("size", [(1024, 1024), (2048, 2048), (3072, 3072), (4096, 4096)])
def test_ccd_sizes_are_not_taken_for_modules(size):
    for pixel in (0.075, 0.172, 0.150, 0.1):
        assert family_of(_panel(pixel, size)) is None


def test_eiger_sizes_need_eiger_pixels():
    assert family_of(_panel(0.172, (4148, 4362))) is None
