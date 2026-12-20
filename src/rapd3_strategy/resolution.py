"""Stage 2: how far the crystal diffracts, and where to put the detector.

From the snapshot's integrated reflections (summation intensities, which need no profiles
and so work on one or two frames):

1. Correct each intensity for Lorentz-polarisation, detector efficiency and partiality, and
   fit the falloff with resolution to ``K <J>(s) exp(-B s*^2 / 2)``, where ``<J>`` is the
   average intensity of a protein (``protein.py``): a scale and a B factor, with their
   covariance (Popov & Bourenkov 2003).
2. Model each measurement's variance from what the snapshot shows: the photons in the spot,
   the background under its foreground pixels, and a fraction of the intensity for
   systematic error (Diederichs 2010).
3. Predict, for a planned sweep, every recording of every unique reflection (stage 1's
   prediction), draw true intensities from Wilson statistics about the fitted falloff, and
   merge: <I/sigma> and CC1/2 by resolution shell.
4. Read off the resolution limits, and the longest detector distance that records them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import protein
from .model import Model
from .predict import Recording, detector_resolution
from .reflections import SEED, Enumerated, Units, expected_lattice_points, sampled_units
from .reflections_io import BAD, INTEGRATED_PRF, INTEGRATED_SUM, Reflections
from .symmetry import Lattice

N_SIGMA = 3.0  # foreground spans plus and minus this many sigma_m, as DIALS and mxi
# Hexagonal ice rings (Å): a ring is left out of the fit when the background on it is high.
ICE_RINGS = (3.897, 3.669, 3.441, 2.671, 2.249, 2.072, 1.948, 1.918, 1.883, 1.721)
ICE_HALF_WIDTH = 0.004  # in 1/d, Å^-1
ICE_EXCESS = 1.3  # background on the ring over its neighbours that marks ice


@dataclass(frozen=True)
class Settings:
    """What stage 2 needs beyond the snapshot."""

    min_partiality: float = 0.5
    n_shells: int = 20  # for the fit and the noise model; at least 10
    systematic: float = 0.02  # k: sigma includes k * I, as 1/ISa
    # Which intensities the reduction will merge: "summation", or "profile" (profile-fitted,
    # with the gain in precision over summation measured on the snapshot itself).
    intensities: str = "summation"
    error_scale: float = 1.0  # a: every sigma times this, as a scaling program's error model
    isigma: float = 2.0  # merged <I/sigma> at the predicted limit
    cc_half: float = 0.3  # CC1/2 at the predicted limit
    snapshot_isigma: float = 1.0  # <I/sigma> per reflection at the snapshot's own limit
    # The planned sweep: start and range (degrees), degrees per image, and photons per
    # degree relative to the snapshot's.
    start: float = 0.0
    range: float = 360.0
    oscillation: float | None = None  # default: the snapshot's
    exposure: float = 1.0
    max_units: int = 20_000
    probe: float = 0.8  # predict out to this fraction of the snapshot's last reflection's d
    # Detector distance.
    distance_limits: tuple[float, float] = (100.0, 1000.0)  # mm; a site sets its own
    edge_margin: float = 0.02  # the target resolution this fraction inside the nearest edge
    spot_gap: float = 0.5  # spots kept apart by this fraction of their size


@dataclass(frozen=True)
class Measured:
    """The snapshot's usable reflections, corrected to full intensities."""

    d: np.ndarray
    intensity: np.ndarray  # corrected: raw * lp / (qe * partiality)
    variance: np.ndarray  # of the corrected intensity
    raw: np.ndarray  # as integrated: the recorded part, before any correction
    raw_variance: np.ndarray
    background: np.ndarray  # counts per pixel per image
    foreground: np.ndarray  # pixels
    background_pixels: np.ndarray
    zeta: np.ndarray
    partiality: np.ndarray
    profile_variance: np.ndarray | None = None  # raw, where profile fitting succeeded; else NaN

    @property
    def dss(self) -> np.ndarray:
        return 1.0 / self.d**2

    @property
    def raw_isigma(self) -> np.ndarray:
        return self.raw / np.sqrt(self.raw_variance)

    def __len__(self) -> int:
        return len(self.d)


def measured(refl: Reflections, min_partiality: float = 0.5) -> Measured:
    """The reflections integrated by summation, not flagged bad, and recorded with at least
    ``min_partiality`` of their intensity."""
    flags = refl["flags"].astype(np.uint64)
    ok = (flags & np.uint64(INTEGRATED_SUM)) != 0
    ok &= (flags & np.uint64(BAD)) == 0
    var = refl["intensity.sum.variance"]
    ones = np.ones(len(refl))
    p = refl.columns.get("partiality", ones)
    lp, qe = refl["lp"], refl.columns.get("qe", ones)
    ok &= (var > 0) & np.isfinite(var) & (lp > 0) & (qe > 0) & (refl["d"] > 0)
    ok &= p >= min_partiality
    f = lp[ok] / (qe[ok] * p[ok])
    raw, var = refl["intensity.sum.value"][ok], var[ok]
    nbg = refl.columns.get("num_pixels.background_used", refl["num_pixels.background"])[ok]
    prf = None
    if "intensity.prf.variance" in refl:
        fitted = (flags & np.uint64(INTEGRATED_PRF)) != 0
        v = refl["intensity.prf.variance"]
        prf = np.where(fitted & (v > 0), v, np.nan)[ok]
    return Measured(
        d=refl["d"][ok],
        intensity=raw * f,
        variance=var * f * f,
        raw=raw,
        raw_variance=var,
        background=refl["background.mean"][ok],
        foreground=refl["num_pixels.foreground"][ok].astype(float),
        background_pixels=nbg.astype(float),
        zeta=np.abs(refl["zeta"][ok]),
        partiality=p[ok],
        profile_variance=prf,
    )


def _equal_count_shells(dss: np.ndarray, n_shells: int) -> list[np.ndarray]:
    order = np.argsort(dss)
    return [s for s in np.array_split(order, n_shells) if len(s)]


def iced_rings(m: Measured) -> list[float]:
    """The ice rings on which the background stands well above its neighbours'."""
    inv_d = 1.0 / m.d
    out = []
    for ring in ICE_RINGS:
        on = np.abs(inv_d - 1.0 / ring) < ICE_HALF_WIDTH
        near = (np.abs(inv_d - 1.0 / ring) < 5 * ICE_HALF_WIDTH) & ~on
        enough = on.sum() >= 5 and near.sum() >= 10
        if enough and np.median(m.background[on]) > ICE_EXCESS * np.median(m.background[near]):
            out.append(ring)
    return out


def _off_rings(m: Measured, rings: list[float]) -> np.ndarray:
    keep = np.ones(len(m), dtype=bool)
    for ring in rings:
        keep &= np.abs(1.0 / m.d - 1.0 / ring) >= ICE_HALF_WIDTH
    return keep


@dataclass(frozen=True)
class Falloff:
    """<I(s)> = K <J>(s) exp(-B s*^2 / 2), for full reflections at the snapshot's photons
    per degree, corrected for Lorentz-polarisation and detector efficiency."""

    log_k: float
    b: float
    covariance: np.ndarray  # of (log_k, b)
    dss_range: tuple[float, float]  # where the fit has data
    shells: list[dict]  # per shell: d, <I>, its error, the fitted value, whether used
    ice_rings: list[float]

    def mean_intensity(self, dss: np.ndarray, b: float | None = None) -> np.ndarray:
        b = self.b if b is None else b
        return np.exp(self.log_k - 0.5 * b * dss) * protein.mean_intensity(dss)

    @property
    def b_sigma(self) -> float:
        return float(np.sqrt(self.covariance[1, 1]))


def fit_falloff(m: Measured, n_shells: int = 20) -> Falloff:
    """Weighted least squares of ln <I> - ln <J> against s*^2, over equal-count shells
    whose mean is significant (more than twice its error)."""
    rings = iced_rings(m)
    keep = _off_rings(m, rings)
    dss, inten = m.dss[keep], m.intensity[keep]
    n_shells = max(10, min(n_shells, len(dss) // 20))
    shells, xs, ys, ws = [], [], [], []
    for idx in _equal_count_shells(dss, n_shells):
        if len(idx) < 5:
            continue
        mean = float(inten[idx].mean())
        err = float(inten[idx].std(ddof=1) / np.sqrt(len(idx)))
        x = float(dss[idx].mean())
        used = mean > 2.0 * err
        shells.append({"d": x**-0.5, "mean": mean, "error": err, "n": len(idx), "used": used})
        if used:
            xs.append(x)
            ys.append(np.log(mean) - np.log(protein.mean_intensity(np.array([x]))[0]))
            ws.append((mean / err) ** 2)
    if len(xs) < 3:
        raise ValueError(
            f"too few significant shells to fit the falloff ({len(xs)} of {len(shells)}): "
            "the snapshot shows too little diffraction"
        )
    x, y, w = np.array(xs), np.array(ys), np.array(ws)
    a = np.stack([np.ones_like(x), -0.5 * x], axis=1)
    aw = a * w[:, None]
    normal = a.T @ aw
    coef = np.linalg.solve(normal, aw.T @ y)
    resid = y - a @ coef
    chi2 = float((w * resid**2).sum() / max(1, len(x) - 2))
    cov = np.linalg.inv(normal) * max(1.0, chi2)
    falloff = Falloff(
        float(coef[0]), float(coef[1]), cov, (float(x.min()), float(x.max())), shells, rings
    )
    for s in shells:
        s["fitted"] = float(falloff.mean_intensity(np.array([s["d"] ** -2]))[0])
    return falloff


@dataclass(frozen=True)
class Noise:
    """What the variance of a measurement is made of, by resolution, from the snapshot."""

    dss: np.ndarray  # nodes
    background: np.ndarray  # counts per pixel per image, at the snapshot's exposure
    pixels_per_image: np.ndarray  # foreground pixels per image a spot covers
    background_ratio: float  # foreground over background pixels
    sigma_m: float  # degrees
    oscillation: float  # the snapshot's degrees per image
    systematic: float
    error_scale: float
    profile_gain: np.ndarray | None = None  # summation over profile-fitted variance, by node

    def images(self, zeta: np.ndarray, oscillation: float) -> np.ndarray:
        """Images a spot's foreground spans: plus and minus N_SIGMA sigma_m, which is
        sigma_m / |zeta| in the rotation angle."""
        with np.errstate(divide="ignore"):
            return 2.0 * N_SIGMA * self.sigma_m / (np.maximum(zeta, 1e-3) * oscillation) + 1.0

    def variance(self, raw, dss, zeta, oscillation, exposure):
        """Variance of raw intensities ``raw`` recorded at ``exposure`` times the snapshot's
        photons per degree, ``oscillation`` degrees per image."""
        per_image = exposure * oscillation / self.oscillation
        bg = np.interp(dss, self.dss, self.background) * per_image
        nfg = np.interp(dss, self.dss, self.pixels_per_image) * self.images(zeta, oscillation)
        var = np.maximum(raw, 0.0) + nfg * bg * (1.0 + self.background_ratio)
        if self.profile_gain is not None:
            var = var / np.interp(dss, self.dss, self.profile_gain)
        var += (self.systematic * raw) ** 2
        return var * self.error_scale**2


def noise_model(m: Measured, sigma_m: float, oscillation: float, settings: Settings) -> Noise:
    full = m.partiality > 0.99
    if full.sum() < 50:
        full = np.ones(len(m), dtype=bool)
    nodes, bgs, pix, gains = [], [], [], []
    per_image = m.foreground / Noise(
        np.zeros(1), np.zeros(1), np.zeros(1), 0.0, sigma_m, oscillation, 0.0, 1.0
    ).images(m.zeta, oscillation)
    for idx in _equal_count_shells(m.dss, max(10, min(settings.n_shells, len(m) // 20))):
        nodes.append(float(m.dss[idx].mean()))
        bgs.append(float(np.median(m.background[idx])))
        f = idx[full[idx]]
        pix.append(float(np.median(per_image[f if len(f) >= 5 else idx])))
        if m.profile_variance is not None:
            both = idx[np.isfinite(m.profile_variance[idx])]
            if len(both) >= 5:
                ratio_v = m.raw_variance[both] / m.profile_variance[both]
                gains.append(float(max(1.0, np.median(ratio_v))))
            else:
                gains.append(np.nan)
    ratio = float(np.median(m.foreground / np.maximum(m.background_pixels, 1.0)))
    gain = None
    if settings.intensities == "profile":
        g = np.array(gains, dtype=float)
        if len(g) != len(nodes) or not np.isfinite(g).any():
            raise ValueError(
                "profile-fitted intensities were asked for, but the snapshot has none: "
                "use summation"
            )
        ok = np.isfinite(g)
        gain = np.interp(np.array(nodes), np.array(nodes)[ok], g[ok])
    elif settings.intensities != "summation":
        raise ValueError(f"intensities must be summation or profile, not {settings.intensities}")
    return Noise(
        np.array(nodes),
        np.array(bgs),
        np.array(pix),
        ratio,
        sigma_m,
        oscillation,
        settings.systematic,
        settings.error_scale,
        gain,
    )


def self_check(m: Measured, noise: Noise) -> list[dict]:
    """The noise model against the snapshot's own sigmas, by shell, on fully recorded
    reflections: the model's sigma for each reflection's measured intensity, over the sigma
    integration gave it (no systematic term, which integration does not add). Near 1 where
    the model holds."""
    full = m.partiality > 0.99
    if full.sum() < 50:
        return []
    bare = Noise(
        noise.dss,
        noise.background,
        noise.pixels_per_image,
        noise.background_ratio,
        noise.sigma_m,
        noise.oscillation,
        0.0,
        1.0,
    )
    dss, raw, zeta, var = m.dss[full], m.raw[full], m.zeta[full], m.raw_variance[full]
    out = []
    for idx in _equal_count_shells(dss, 10):
        predicted = bare.variance(raw[idx], dss[idx], zeta[idx], noise.oscillation, 1.0)
        ratio = np.sqrt(np.median(predicted) / np.median(var[idx]))
        out.append({"d": float(dss[idx].mean() ** -0.5), "sigma_ratio": float(ratio)})
    return out


@dataclass(frozen=True)
class Shells:
    """Predicted merged statistics by resolution shell."""

    d_max: np.ndarray
    d_min: np.ndarray
    multiplicity: np.ndarray
    completeness: np.ndarray
    isigma: np.ndarray  # merged <I/sigma>
    cc_half: np.ndarray

    def rows(self) -> list[dict]:
        return [
            {
                "d_max": float(self.d_max[i]),
                "d_min": float(self.d_min[i]),
                "multiplicity": float(self.multiplicity[i]),
                "completeness": float(self.completeness[i]),
                "isigma": float(self.isigma[i]),
                "cc_half": float(self.cc_half[i]),
            }
            for i in range(len(self.d_max))
        ]


def shell_edges(d_max: float, d_min: float, n: int) -> np.ndarray:
    """Edges (Å, falling) of ``n`` shells of equal reciprocal volume."""
    lo, hi = (1.0 / d_max**3 if d_max > 0 else 0.0), 1.0 / d_min**3
    return np.linspace(lo, hi, n + 1) ** (-1.0 / 3.0)


def unique_reflections(
    model: Model, lattice: Lattice, ops, d_min: float, rec: Recording, max_units: int
) -> Units:
    """Stage 1's unique reflections and their recordings in a full turn, out to d_min."""
    n_points = expected_lattice_points(lattice, d_min)
    if n_points / (2 * len(ops)) <= max_units and n_points <= 2_000_000:
        return Enumerated(model, lattice, d_min, 0.0, rec).units(ops)
    return sampled_units(model, lattice, ops, d_min, 0.0, rec, max_units)


def predict(
    units: Units,
    falloff: Falloff,
    noise: Noise,
    edges: np.ndarray,
    start: float,
    width: float,
    oscillation: float,
    exposure: float = 1.0,
    b: float | None = None,
) -> Shells:
    """Merged statistics of a sweep from ``start`` over ``width`` degrees."""
    rng = np.random.default_rng(SEED)
    inside = ((units.obs_phi - start) % 360.0) < width
    unit = units.obs_unit[inside]
    dss = units.s2[unit]
    lp, qe, zeta = units.obs_lp[inside], units.obs_qe[inside], units.obs_zeta[inside]
    # True intensities: Wilson statistics about the fitted mean (acentric).
    wilson = rng.exponential(1.0, size=units.n)
    true_unit = exposure * falloff.mean_intensity(units.s2, b) * wilson
    raw = true_unit[unit] * qe / lp
    var_corr = noise.variance(raw, dss, zeta, oscillation, exposure) * (lp / qe) ** 2
    inv = np.bincount(unit, weights=1.0 / var_corr, minlength=units.n)
    mult = np.bincount(unit, minlength=units.n)
    seen = mult > 0
    sigma = np.full(units.n, np.inf)
    sigma[seen] = 1.0 / np.sqrt(inv[seen])
    d_unit = units.s2**-0.5
    n = len(edges) - 1
    out = {k: np.zeros(n) for k in ("mult", "comp", "isig", "cc")}
    for i in range(n):
        s = (d_unit <= edges[i]) & (d_unit > edges[i + 1])
        w = units.weight[s]
        if w.sum() == 0:
            continue
        r = s & seen
        wr = units.weight[r]
        out["comp"][i] = wr.sum() / w.sum()
        if wr.sum() == 0:
            continue
        out["mult"][i] = np.average(mult[r], weights=wr)
        out["isig"][i] = np.average(true_unit[r] / sigma[r], weights=wr)
        signal = np.average((true_unit[r] - np.average(true_unit[r], weights=wr)) ** 2, weights=wr)
        # Each half data set has half the recordings: twice the variance of the mean.
        half_noise = np.average(2.0 * sigma[r] ** 2, weights=wr)
        out["cc"][i] = signal / (signal + half_noise)
    return Shells(edges[:-1], edges[1:], out["mult"], out["comp"], out["isig"], out["cc"])


def crossing(shells: Shells, values: np.ndarray, threshold: float) -> float | None:
    """The resolution (Å) at which ``values`` (by shell, low to high resolution) first falls
    below ``threshold``, interpolated in s*^2 between shell centres; None if it never does."""
    mid = 0.5 * (shells.d_max**-2 + shells.d_min**-2)
    valid = shells.completeness > 0
    mid, v = mid[valid], values[valid]
    below = np.nonzero(v < threshold)[0]
    if len(below) == 0:
        return None
    i = below[0]
    if i == 0:
        return float(mid[0] ** -0.5)
    x0, x1, y0, y1 = mid[i - 1], mid[i], v[i - 1], v[i]
    x = x0 + (y0 - threshold) * (x1 - x0) / (y0 - y1)
    return float(x**-0.5)


def snapshot_limit(m: Measured, threshold: float = 1.0) -> float | None:
    """Where the snapshot's own <I/sigma> per reflection falls below ``threshold``."""
    idx = _equal_count_shells(m.dss, max(10, min(20, len(m) // 30)))
    dss = np.array([m.dss[i].mean() for i in idx])
    isig = np.array([m.raw_isigma[i].mean() for i in idx])
    below = np.nonzero(isig < threshold)[0]
    if len(below) == 0:
        return None
    i = below[0]
    if i == 0:
        return float(dss[0] ** -0.5)
    x = dss[i - 1] + (isig[i - 1] - threshold) * (dss[i] - dss[i - 1]) / (isig[i - 1] - isig[i])
    return float(x**-0.5)


@dataclass(frozen=True)
class DistanceChoice:
    distance: float
    edge_resolution: float  # at the nearest edge, at that distance
    corner_resolution: float
    limited_by: str  # what set it: resolution, maximum distance, minimum distance, spots
    spot_minimum: float  # the shortest distance that keeps spots apart
    notes: list[str] = field(default_factory=list)


def choose_distance(
    model: Model, target: float, spot_mm: float, settings: Settings
) -> DistanceChoice:
    """The longest distance at which ``target`` (Å) is inside the nearest detector edge by
    the margin, within the limits, and with spots kept apart."""
    lo, hi = settings.distance_limits
    want = target * (1.0 - settings.edge_margin)

    def edge(dist: float) -> float:
        return detector_resolution(model.with_distance(dist))[0]

    a_max = max(model.cell[:3])
    spot_min = a_max * spot_mm * (1.0 + settings.spot_gap) / model.wavelength
    notes = []
    if edge(hi) <= want:
        dist, by = hi, "maximum distance"
    elif edge(lo) > want:
        dist, by = lo, "minimum distance"
        notes.append(
            f"{target:.2f} Å is beyond the nearest edge even at {lo:.0f} mm: it is recorded "
            "only towards the corners"
        )
    else:
        a, b = lo, hi  # edge(a) <= want < edge(b)
        for _ in range(60):
            mid = 0.5 * (a + b)
            if edge(mid) <= want:
                a = mid
            else:
                b = mid
        dist, by = a, "resolution"
    if dist < spot_min:
        notes.append(
            f"spots of {spot_mm:.2f} mm from a {a_max:.0f} Å axis need {spot_min:.0f} mm to "
            "stay apart"
        )
        if spot_min <= hi and by != "minimum distance":
            dist, by = spot_min, "spots"
            notes.append(f"at {dist:.0f} mm the target resolution is not on the detector")
    edge_d, corner_d = detector_resolution(model.with_distance(dist))
    return DistanceChoice(float(dist), edge_d, corner_d, by, float(spot_min), notes)


SCHEMA = "rapd3-strategy/resolution/1"


@dataclass(frozen=True)
class Limit:
    d: float | None  # Å; None when the criterion holds to the end of the prediction
    low: float | None  # from the B factor one standard deviation lower (better)
    high: float | None  # one standard deviation higher (worse)


@dataclass(frozen=True)
class ResolutionResult:
    point_group: str
    falloff: Falloff
    check: list[dict]
    snapshot_limit: float | None
    isigma_limit: Limit
    cc_half_limit: Limit
    shells: Shells
    target: float | None
    distance: DistanceChoice | None
    measured_d_min: float
    settings: Settings
    warnings: list[str]
    # What stage 3 predicts with; not written to the JSON.
    model: Model | None = None
    noise: Noise | None = None
    units: Units | None = None
    edges: np.ndarray | None = None


def _merging_ops(model: Model, lattice: Lattice, space_group: str | None):
    """The symmetry to merge in: the given one, else the cell's lowest metric symmetry when
    the cell fits it closely, else the indexed one (stage 1's 'likely' symmetry)."""
    from .geometry import TIGHT_MISFIT
    from .symmetry import candidates

    cands = candidates(model, lattice, space_group=space_group)
    given = next((c for c in cands if "given" in c.roles), None)
    if given is not None:
        return given
    lowest = next(c for c in cands if "metric-lowest" in c.roles)
    if lowest.misfit <= TIGHT_MISFIT:
        return lowest
    return next(c for c in cands if "indexed" in c.roles)


def _shifted(falloff: Falloff, sign: float) -> Falloff:
    """The falloff with B one standard deviation up or down, ln K moved with it."""
    cov = falloff.covariance
    db = sign * float(np.sqrt(cov[1, 1]))
    dk = cov[0, 1] / cov[1, 1] * db if cov[1, 1] > 0 else 0.0
    return Falloff(
        falloff.log_k + dk,
        falloff.b + db,
        cov,
        falloff.dss_range,
        falloff.shells,
        falloff.ice_rings,
    )


def resolution(
    model: Model,
    refl: Reflections,
    settings: Settings | None = None,
    space_group: str | None = None,
) -> ResolutionResult:
    """Stage 2 for a snapshot: ``model`` from its ``.expt``, ``refl`` its integrated
    reflections."""
    from .symmetry import lattice_of

    settings = settings or Settings()
    warnings = []
    if model.sigma_m is None:
        raise ValueError("the .expt has no profile model (sigma_m): give an integrated .expt")
    if model.scan_step <= 0:
        raise ValueError("the .expt has no scan: the degrees per image are unknown")
    m = measured(refl, settings.min_partiality)
    if len(m) < 100:
        raise ValueError(f"only {len(m)} usable integrated reflections: too few to fit")
    falloff = fit_falloff(m, settings.n_shells)
    if falloff.ice_rings:
        rings = ", ".join(f"{r:.2f}" for r in falloff.ice_rings)
        warnings.append(f"ice rings at {rings} Å left out of the fit")
    noise = noise_model(m, model.sigma_m, model.scan_step, settings)
    check = self_check(m, noise)
    bad = [c for c in check if not 0.7 < c["sigma_ratio"] < 1.4]
    if bad:
        warnings.append(
            f"the noise model's sigmas differ from the snapshot's by more than 40% in "
            f"{len(bad)} of {len(check)} shells"
        )
    lattice = lattice_of(model)
    cand = _merging_ops(model, lattice, space_group)
    measured_d_min = float(m.d.min())
    d_probe = max(settings.probe * measured_d_min, 0.5 * model.wavelength * 1.01)
    # The crystal's limit, wherever the detector is: every diffracted beam counts.
    rec = Recording(ideal_detector=True, least_measured=0.5)
    units = unique_reflections(model, lattice, cand.ops, d_probe, rec, settings.max_units)
    edges = shell_edges(min(30.0, float(m.d.max())), d_probe, 40)
    osc = settings.oscillation or model.scan_step

    def limits(f: Falloff) -> tuple[float | None, float | None, Shells]:
        sh = predict(units, f, noise, edges, settings.start, settings.range, osc, settings.exposure)
        return (
            crossing(sh, sh.isigma, settings.isigma),
            crossing(sh, sh.cc_half, settings.cc_half),
            sh,
        )

    isig, cc, shells = limits(falloff)
    isig_lo, cc_lo, _ = limits(_shifted(falloff, -1.0))
    isig_hi, cc_hi, _ = limits(_shifted(falloff, +1.0))
    for d in (isig, cc):
        if d is not None and d < measured_d_min:
            warnings.append(
                f"the limit at {d:.2f} Å is beyond the snapshot's last reflection "
                f"({measured_d_min:.2f} Å): extrapolated"
            )
            break
    target = cc if cc is not None else isig
    choice = None
    if target is not None:
        spot_px = 2.0 * np.sqrt(noise.pixels_per_image[0] / np.pi)
        pixel = model.panels[0].pixel_mm[0] if model.panels[0].pixel_mm else 0.075
        choice = choose_distance(model, target, spot_px * pixel, settings)
        warnings.extend(choice.notes)
    else:
        warnings.append("no limit within the prediction: the crystal diffracts beyond it")
    return ResolutionResult(
        point_group=cand.point_group,
        falloff=falloff,
        check=check,
        snapshot_limit=snapshot_limit(m, settings.snapshot_isigma),
        isigma_limit=Limit(isig, isig_lo, isig_hi),
        cc_half_limit=Limit(cc, cc_lo, cc_hi),
        shells=shells,
        target=target,
        distance=choice,
        measured_d_min=measured_d_min,
        settings=settings,
        warnings=warnings,
        model=model,
        noise=noise,
        units=units,
        edges=edges,
    )


def _limit_json(limit: Limit) -> dict:
    return {"d": limit.d, "interval": [limit.low, limit.high]}


def to_json(result: ResolutionResult, inputs: dict | None = None) -> dict:
    s = result.settings
    f = result.falloff
    out = {
        "schema": SCHEMA,
        "input": inputs or {},
        "settings": {
            "intensities": s.intensities,
            "sweep": {
                "start": s.start,
                "range": s.range,
                "oscillation": s.oscillation,
                "exposure": s.exposure,
            },
            "systematic": s.systematic,
            "error_scale": s.error_scale,
            "isigma": s.isigma,
            "cc_half": s.cc_half,
            "distance_limits": list(s.distance_limits),
        },
        "merging_point_group": result.point_group,
        "falloff": {
            "b": f.b,
            "b_sigma": f.b_sigma,
            "log_k": f.log_k,
            "d_range": [f.dss_range[0] ** -0.5, f.dss_range[1] ** -0.5],
            "ice_rings": f.ice_rings,
            "shells": f.shells,
        },
        "noise_check": result.check,
        "limits": {
            "snapshot": result.snapshot_limit,
            "isigma": _limit_json(result.isigma_limit),
            "cc_half": _limit_json(result.cc_half_limit),
            "measured_d_min": result.measured_d_min,
        },
        "shells": result.shells.rows(),
        "warnings": result.warnings,
    }
    c = result.distance
    if c is not None:
        out["distance"] = {
            "target": result.target,
            "distance": c.distance,
            "limited_by": c.limited_by,
            "edge_resolution": c.edge_resolution,
            "corner_resolution": c.corner_resolution,
            "spot_minimum": c.spot_minimum,
        }
    return out
