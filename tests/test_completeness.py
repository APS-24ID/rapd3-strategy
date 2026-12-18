"""The sweep against a direct count, on random recordings."""

import numpy as np
import pytest

from rapd3_strategy.completeness import sweep


def _direct(uid, phi, margin, weight, start, width):
    b = (phi - margin - start) % 360.0
    inside = b + 2 * margin <= width + 1e-9
    covered = np.zeros(len(weight), dtype=bool)
    covered[uid[inside]] = True
    return (covered * weight).sum() / weight.sum()


@pytest.mark.parametrize("with_margin", [False, True])
def test_sweep_matches_direct_count(with_margin):
    rng = np.random.default_rng(1)
    n = 400
    uid = rng.integers(0, n, size=3000)
    phi = rng.uniform(0, 360, size=3000)
    margin = np.full(3000, 0.3) if with_margin else np.zeros(3000)
    weight = rng.uniform(0.5, 2.0, size=n + 20)  # 20 never recorded
    s = sweep(uid, phi, margin, weight, weight.sum(), target=0.9, step=5.0)
    for i in range(0, len(s.starts), 7):
        for width in (10.0, 45.0, 90.0, 200.0):
            assert s.at(i, width) == pytest.approx(
                _direct(uid, phi, margin, weight, s.starts[i], width), abs=2e-3
            )
    assert s.max_completeness == pytest.approx(
        weight[:n][np.isin(np.arange(n), uid)].sum() / weight.sum()
    )
    # The smallest range found reaches the target, and 0.1 degree less does not.
    i = s.best
    r = s.min_range[i]
    assert _direct(uid, phi, margin, weight, s.starts[i], r) >= 0.9 * (1 - 1e-6)
    assert _direct(uid, phi, margin, weight, s.starts[i], r - 0.1) < 0.9
