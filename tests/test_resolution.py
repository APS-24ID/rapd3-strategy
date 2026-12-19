"""Stage 2 against the insulin test data: two 1-degree wedges of sweep ins10_1, integrated
by DIALS and by mxi, predict the merged statistics of the whole 360-degree sweep, which
``insulin_merged_truth.json`` records (Winter, Aragão & Bertram 2023, Zenodo,
doi:10.5281/zenodo.8376818; see tests/fixtures/README.md)."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from rapd3_strategy import protein
from rapd3_strategy.cli import main
from rapd3_strategy.model import read_expt
from rapd3_strategy.predict import Recording, detector_efficiency, detector_resolution, lp_factor
from rapd3_strategy.reflections_io import Reflections, read_reflections
from rapd3_strategy.resolution import (
    Falloff,
    Measured,
    Settings,
    choose_distance,
    crossing,
    fit_falloff,
    measured,
    noise_model,
    predict,
    resolution,
    self_check,
    unique_reflections,
)
from rapd3_strategy.symmetry import candidates, lattice_of

FIXTURES = Path(__file__).parent / "fixtures"
EXPT = FIXTURES / "insulin_cI.expt"
TRUTH = json.loads((FIXTURES / "insulin_merged_truth.json").read_text())

# From cctbx (mmtbx.scaling.absolute_scaling) in CCP4 9: gamma_protein, and Sigma f^2 (1 +
# gamma) for 100 residues divided by 100, at these d*^2.
CCTBX_DSS = [0.004, 0.054, 0.104, 0.154, 0.204, 0.254, 0.304, 0.354, 0.404, 0.454, 0.504]
CCTBX_GAMMA = [
    -0.3567959177228194, 0.1852322709820043, -0.08481860142431778, -0.23619292966396382,
    -0.044910903587745285, -0.07298644800372661, -0.2567593370875636, -0.2952791790911497,
    -0.2519610822080497, -0.23541849737301251, -0.2493435168124769,
]  # fmt: skip
CCTBX_J = [
    211.1778114296996, 278.6496404022517, 161.92332786208033, 105.8987955418338,
    107.22605707042642, 86.55992146231873, 59.010783376394635, 48.464648610483074,
    45.26513133499892, 41.26394316864015, 36.56029693165911,
]  # fmt: skip


def _snapshot(name: str) -> Reflections:
    z = np.load(FIXTURES / f"insulin_snapshot_{name}.npz")
    cols = {k.replace("__", "."): z[k] for k in z.files if k != "source"}
    cols = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in cols.items()}
    cols["flags"] = cols["flags"].astype(np.uint64)
    return Reflections(cols, {}, str(z["source"]))


@pytest.fixture(scope="module")
def model():
    return read_expt(EXPT)


def test_protein_curve_matches_cctbx():
    dss = np.array(CCTBX_DSS)
    assert protein.gamma(dss) == pytest.approx(CCTBX_GAMMA, abs=1e-12)
    # The form factors differ a little: cctbx uses Waasmaier & Kirfel, this IT92.
    assert protein.mean_intensity(dss) == pytest.approx(CCTBX_J, rel=0.005)


def test_lp_and_efficiency_match_dials(model):
    r = _snapshot("dials")
    first = r["id"] == 0
    s1 = r["s1"][first].astype(np.float64)
    assert lp_factor(model, s1) == pytest.approx(r["lp"][first], rel=1e-4)
    assert detector_efficiency(model, s1) == pytest.approx(r["qe"][first], rel=1e-4)


def _encode(obj) -> bytes:
    """A msgpack encoder for what DIALS writes, to make a .refl for the reader."""
    if isinstance(obj, str):
        b = obj.encode()
        return (
            bytes([0xD9, len(b)]) + b if len(b) < 256 else b"\xda" + struct.pack(">H", len(b)) + b
        )
    if isinstance(obj, bytes):
        return b"\xc6" + struct.pack(">I", len(obj)) + obj
    if isinstance(obj, bool):
        return b"\xc3" if obj else b"\xc2"
    if isinstance(obj, int):
        return b"\xcf" + struct.pack(">Q", obj)
    if isinstance(obj, list):
        return b"\xdd" + struct.pack(">I", len(obj)) + b"".join(_encode(x) for x in obj)
    if isinstance(obj, dict):
        body = b"".join(_encode(k) + _encode(v) for k, v in obj.items())
        return b"\xdf" + struct.pack(">I", len(obj)) + body
    raise TypeError(obj)


def write_refl(path: Path, refl: Reflections):
    types = {np.dtype("float64"): "double", np.dtype("uint64"): "std::size_t"}
    data = {}
    for name, a in refl.columns.items():
        a = np.ascontiguousarray(a)
        if a.ndim == 2 and a.shape[1] == 3:
            data[name] = ["vec3<double>", [len(a), a.astype("<f8").tobytes()]]
        elif a.dtype.kind == "i":
            data[name] = ["int", [len(a), a.astype("<i4").tobytes()]]
        else:
            data[name] = [types[a.dtype], [len(a), a.tobytes()]]
    table = {"identifiers": {}, "nrows": len(refl), "data": data}
    path.write_bytes(_encode(["dials::af::reflection_table", 1, table]))


def test_reads_refl_and_rflx(tmp_path):
    import h5py

    r = _snapshot("dials")
    write_refl(tmp_path / "x.refl", r)
    back = read_reflections(tmp_path / "x.refl")
    assert back.source == "dials" and len(back) == len(r)
    assert back["intensity.sum.value"] == pytest.approx(r["intensity.sum.value"])
    assert back["s1"].shape == (len(r), 3)
    with h5py.File(tmp_path / "x.rflx", "w") as f:
        for part, keep in enumerate((r["id"] == 0, r["id"] == 1)):
            g = f.create_group(f"reflections/{part}")
            for name in ("d", "intensity.sum.value", "flags"):
                g[name] = r[name][keep]
    back = read_reflections(tmp_path / "x.rflx")
    assert back.source == "mxi" and len(back) == len(r)
    with pytest.raises(ValueError):
        (tmp_path / "bad.refl").write_bytes(_encode(["something else", 1, {}]))
        read_reflections(tmp_path / "bad.refl")


def test_falloff_recovers_a_known_b():
    rng = np.random.default_rng(1)
    d = 1.0 / np.sqrt(rng.uniform(1 / 30**2, 1 / 1.8**2, 6000))
    dss = 1.0 / d**2
    mean = np.exp(3.0 - 0.5 * 25.0 * dss) * protein.mean_intensity(dss)
    true = mean * rng.exponential(1.0, len(d))
    var = true + 50.0
    obs = true + rng.normal(0.0, np.sqrt(var))
    ones = np.ones(len(d))
    m = Measured(d, obs, var, obs, var, ones, ones * 50, ones * 300, ones, ones)
    f = fit_falloff(m)
    assert f.b == pytest.approx(25.0, abs=3 * f.b_sigma + 0.5)
    assert f.b_sigma < 2.0


@pytest.fixture(scope="module", params=["dials", "mxi"])
def stage2(request, model):
    settings = Settings()
    m = measured(_snapshot(request.param), settings.min_partiality)
    f = fit_falloff(m, settings.n_shells)
    noise = noise_model(m, model.sigma_m, model.scan_step, settings)
    lattice = lattice_of(model)
    ops = next(c for c in candidates(model, lattice) if "metric-lowest" in c.roles).ops
    units = unique_reflections(model, lattice, ops, 1.2, Recording(least_measured=0.5), 20_000)
    return request.param, m, f, noise, units


def test_noise_model_reproduces_the_snapshot_sigmas(stage2):
    _, m, _, noise, _ = stage2
    ratios = [c["sigma_ratio"] for c in self_check(m, noise)]
    assert len(ratios) == 10
    assert all(0.9 < r < 1.1 for r in ratios)


def test_falloff_of_the_snapshot(stage2):
    _, _, f, _, _ = stage2
    # The two programs agree, and the full sweep's merged intensities fall off at least as
    # steeply (B about 19).
    assert 14.0 < f.b < 18.0
    assert f.b_sigma < 1.0
    assert f.ice_rings == []


def test_prediction_against_the_full_sweep(stage2):
    """Summation intensities predict the full sweep conservatively: merged <I/sigma> 0.55
    to 1 times what was recorded, CC1/2 never above it, both limits within 0.15 Å."""
    name, _, f, noise, units = stage2
    edges = np.array(TRUTH["d_edges"])
    sh = predict(units, f, noise, edges, 0.0, 360.0, 0.1)
    assert sh.multiplicity == pytest.approx(TRUTH["multiplicity"], rel=0.12)
    ratio = sh.isigma / np.array(TRUTH["isigma"])
    assert np.all((ratio > 0.5) & (ratio < 1.05)), (name, ratio)
    assert np.all(sh.cc_half <= np.array(TRUTH["cc_half"]) + 0.005)
    truth_sh = type(sh)(
        sh.d_max, sh.d_min, sh.multiplicity, sh.completeness,
        np.array(TRUTH["isigma"]), np.array(TRUTH["cc_half"]),
    )  # fmt: skip
    true_isigma = crossing(truth_sh, truth_sh.isigma, 2.0)
    assert true_isigma == pytest.approx(1.335, abs=0.01)
    assert crossing(sh, sh.isigma, 2.0) == pytest.approx(true_isigma, abs=0.15)
    assert crossing(sh, sh.cc_half, 0.3) == pytest.approx(TRUTH["cc_half_limit"], abs=0.15)


def test_profile_mode_is_bracketing(model):
    """Profile fitting with the gain mxi reports is optimistic; the truth lies between."""
    m = measured(_snapshot("mxi"))
    f = fit_falloff(m)
    lattice = lattice_of(model)
    ops = next(c for c in candidates(model, lattice) if "metric-lowest" in c.roles).ops
    units = unique_reflections(model, lattice, ops, 1.2, Recording(least_measured=0.5), 20_000)
    edges = np.array(TRUTH["d_edges"])
    out = {}
    for mode in ("summation", "profile"):
        noise = noise_model(m, model.sigma_m, model.scan_step, Settings(intensities=mode))
        out[mode] = predict(units, f, noise, edges, 0.0, 360.0, 0.1).isigma
    truth = np.array(TRUTH["isigma"])
    high = slice(8, None)  # beyond 1.71 Å, where background dominates
    assert np.all(out["summation"][high] < truth[high])
    assert np.all(out["profile"][high] > truth[high])


def test_resolution_recommends_a_distance(model):
    result = resolution(model, _snapshot("dials"))
    assert result.point_group == "23"
    assert result.snapshot_limit == pytest.approx(1.63, abs=0.05)
    assert result.isigma_limit.d == pytest.approx(1.42, abs=0.05)
    assert result.cc_half_limit.d == pytest.approx(1.30, abs=0.05)
    assert result.cc_half_limit.low < result.cc_half_limit.d < result.cc_half_limit.high
    c = result.distance
    assert c.limited_by == "resolution"
    assert c.edge_resolution == pytest.approx(result.target * 0.98, abs=0.005)
    assert 140 < c.distance < 170  # nearer than the 170 mm the sweep was recorded at
    assert result.warnings == []


def test_distance_limits(model):
    far = choose_distance(model, 3.0, 0.6, Settings(distance_limits=(100.0, 400.0)))
    assert far.limited_by == "maximum distance" and far.distance == 400.0
    near = choose_distance(model, 0.9, 0.6, Settings(distance_limits=(150.0, 400.0)))
    assert near.limited_by == "minimum distance" and near.notes
    spots = choose_distance(model, 3.0, 3.0, Settings(distance_limits=(100.0, 1000.0)))
    # Spots of 3 mm from a 78 Å axis need 78 * 3 * 1.5 / 0.954 = 368 mm to stay apart.
    assert spots.spot_minimum == pytest.approx(368, abs=2)
    edge = detector_resolution(model.with_distance(spots.distance))[0]
    assert spots.distance >= 368 or edge <= 3.0


def test_cli(tmp_path, capsys):
    refl = tmp_path / "integrated.refl"
    write_refl(refl, _snapshot("mxi"))
    out = tmp_path / "res.json"
    assert main(["resolution", str(EXPT), str(refl), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Detector distance" in text and "CC1/2 = 0.3" in text
    doc = json.loads(out.read_text())
    assert doc["schema"] == "rapd3-strategy/resolution/1"
    assert doc["merging_point_group"] == "23"
    assert doc["limits"]["cc_half"]["d"] == pytest.approx(1.28, abs=0.05)
    assert doc["distance"]["limited_by"] == "resolution"


def test_too_little_diffraction(model):
    r = _snapshot("dials")
    weak = r.select(np.arange(len(r)) < 50)
    with pytest.raises(ValueError, match="too few"):
        resolution(model, weak)


def test_falloff_type():
    f = Falloff(0.0, 20.0, np.eye(2), (0.01, 0.5), [], [])
    assert f.mean_intensity(np.array([0.25]))[0] < f.mean_intensity(np.array([0.25]), b=10.0)[0]
