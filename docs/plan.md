# Plan for rapd3-strategy

Status: written 2026-12-18. Stage 1 (geometry) is built; stage 2 (resolution and distance)
and stage 3 (exposure and dose, analytic dose) have first versions; the rest is planned.
Facts not yet confirmed are marked *(unverified)*.

## Decisions so far (2026-12-18)

| Question | Decision |
| --- | --- |
| Publish the repo | Yes: public on GitHub now, on PyPI later |
| Read RAPD 2's BEST plugin, export its recorded strategies | Yes |
| Java and RADDOSE-3D on the snapshot workers | Yes |
| Which open protein intensity curve to use | Open: compare both (below) and decide on the benchmark |
| Symmetry policy | Plan the range for the safe symmetry, pick the start for the likely one (below) |
| Snapshot pair 90° apart | Yes: the controls will take two 1° wedges 90° apart. Design for that; the rule for consecutive frames (confidence low, at least 180°) stays only as a fallback |
| Flux, beam and crystal size | Given at firing time, in the stream data |
| Default dose limits | min(30 MGy, 10 MGy × d in Å) for native data at 100 K, as a setting (table below); lower for anomalous and room temperature. Sensitivities measured on reference datasets replace them where they exist (M10) |
| Mini-kappa | In routine use: kappa strategies are in scope |
| Insulin test data | Kept in the repo and cited prominently: Winter, Aragão & Bertram (2023), Zenodo, [doi:10.5281/zenodo.8376818](https://doi.org/10.5281/zenodo.8376818), CC BY 4.0 |

## Principles

- **Calibrate, don't compute from first principles.** The snapshot gives an intensity scale
  and a B factor at a known exposure, transmission and oscillation. Every prediction
  rescales that by photons per degree. Absolute flux matters only for dose.
- **Dose is the budget.** With a photon-counting detector there is no read noise, so
  spreading a fixed dose over more rotation costs time, not merged signal (Holton &
  Frankel 2010; Mueller et al. 2012). Collecting for the safe symmetry costs seconds, not
  data quality.
- **Order of work:** resolution, then distance, then geometry at that distance, then
  exposure, then one more pass if the dose limit lowered the resolution.
- **Small core.** numpy, gemmi and msgpack; everything else is read from files. No DIALS,
  mxi or Java import.

## Stage 1: geometry, follow-ups

| Item | What to build |
| --- | --- |
| Module gaps | The `.expt` carries no mask; gaps are 6.9% of an EIGER2 16M. A table of module layouts keyed by image size, or the pixel mask from the NXmx master file (optional extra). Erode modules by a spot-sized margin. Add `--d-max` for the beamstop. |
| Reflections near the axis | `--min-zeta`, off by default: the full insulin run kept them (1.4% of its observations to 2 Å have \|ζ\| < 0.05 by DIALS's definition), and the truth test fits better without the cut. Ask mxi why its integration log reports so few dropped. |
| Partiality at range ends | Count a reflection when at least 60% of its rocking width is inside the range (as mxi's `--least-measured 0.6`). |
| Speed | Now 1.5–2.5 s for insulin at 2 Å, growing with cell volume. Sample about 30,000 unique reflections with a fixed seed, stratified by resolution; keep `--exact` for the DIALS test. Target under 1 s for any cell. |
| Both wedges | Read every experiment. The two insulin wedges were refined separately and differ by 1.8° in orientation and 3° in beam direction: refine narrow wedges together with beam and detector fixed. Report the orientation spread; average if within 0.5°, else warn. |
| Distance | Evaluate the detector at the header distance or `--distance`, not only as refined. |
| Outputs for stage 3 | Multiplicity against range, completeness by resolution shell, anomalous completeness counted as pairs, and `--evaluate START RANGE` for a given plan. |
| Kappa | In scope (mini-kappa in routine use). Search kappa and phi settings that bring a symmetry axis near the spindle or shorten the range, with goniometer limits and a shadow model as site parameters; also second sweeps at another kappa for anomalous data. |
| Top-up | Later: plan a further sweep from a run already collected (`--have START:RANGE`). |

### Symmetry policy

mxi leaves the lattice in P1 until it has integrated data, and DIALS can recommend too
low a symmetry from narrow wedges, so the program decides from evidence:

- the space group from the project record, when known;
- the metric fit of each candidate, as a number;
- agreement of intensities related by each symmetry operator (pairs and CC, from stage 2):
  supported, contradicted or untested;
- the wedge layout: separated (at least 30° apart), consecutive, or single.

Policies: `given` (the known space group), `likely` (the lowest point group of the
metric symmetry when the fit is tight) and `safe` (the lower of indexed and likely).
**Default (decided):** plan the range for `safe`, choose the start that completes `likely`
soonest, and report where each candidate becomes complete so collection can stop early.
With consecutive frames, mark confidence low and plan at least 180° unless the space group
is given.

## Stage 2: resolution and detector distance

**Input.** Summation intensities (`intensity.sum.value` and variance), not profile-fitted:
one or two frames give too few reference profiles. Read them from the DIALS `.refl`
format (msgpack), which both `dials.integrate` and `mxi integrate` write. mxi is the main
producer in rapd3, DIALS the cross-check. Columns: Miller index, d, intensity and variance,
background mean, foreground pixel count, partiality, LP, ζ, position, experiment.

A spike comes first: can either program give usable partialities and mosaicity from one
or two 1° frames?

**Model** (after Popov & Bourenkov 2003; Bourenkov & Popov 2006):

- ⟨I⟩(s) = K · LP · ⟨J⟩(s) · exp(−2Bs²), with s = 1/(2d) and ⟨J⟩ an average protein
  intensity curve.
- Fit ln K and B by weighted least squares over at least 10 equal-count shells, using
  reflections with partiality ≥ 0.99, or I/p for p ≥ 0.5 with inflated variance.
- Use ⟨J⟩ out to about 12 Å, so low-resolution crystals fit, and leave out ice-ring
  shells.
- Report the covariance and carry it to an interval on the resolution.
- No anisotropic fit from one wedge; say so.

**The ⟨J⟩ curve (decided 2026-12-19: Zwart's `gamma_protein`, ported, below).** Two open curves ship with cctbx (in CCP4 9, BSD-style licence):
Zwart's `gamma_protein` coefficients in `mmtbx/scaling/absolute_scaling.py`, and a
tabulated curve in `cctbx/maptbx/prepare_map_for_docking.py`. Port both with attribution,
and choose on the benchmark.

**Noise.** σ²(I) = I + n_fg·b·(1 + n_fg/n_bg) + (k·I)², with b the background per pixel
from the integrated reflections, binned by 2θ, and k = 1/ISa as a site parameter
(Diederichs 2010). Background per pixel scales with photons per frame and with (D₀/D)² at
fixed 2θ. Each run checks itself: predicted against observed I/σ per shell on the snapshot.

**Resolution.** Report three limits:

- the snapshot's own (observed ⟨I/σ⟩ = 1);
- the predicted limit at merged ⟨I/σ⟩ = 2 (BEST's convention);
- the predicted limit at CC½ = 0.3, the cut the reduction uses (the conversion from I/σ is
  approximate).

If the fit is extrapolated beyond the detector edge, say so. With too few integrated
reflections, fall back to the falloff of spot counts and say `basis: spots`.

**Distance.** All limits come from a site file.

- Put the target resolution on the nearest detector edge, with a margin.
- Clamp to the distance limits.
- Keep spots apart: D ≥ a_max · (spot size + margin) / λ.
- Check the beamstop shadow.
- Prefer the longest distance that holds the target, since background per pixel falls
  as 1/D².
- Report which constraint set the answer.

### Stage 2 results (2026-12-19)

- **Input (M2).** mxi's `.rflx` is HDF5 (bitshuffle-LZ4), not msgpack; it holds DIALS's
  columns under DIALS's names, and `mxi convert` makes a `.refl`. Both are read: `.refl`
  by a small msgpack decoder (no new dependency), `.rflx` with h5py and hdf5plugin as an
  optional extra. From two 1° wedges (ten 0.1° images each) of the insulin sweep, DIALS
  gives 4,771 usable summation intensities and mxi 4,897. DIALS keeps reflections whose
  centres lie outside the wedge (median partiality 0.02); mxi keeps only those inside.
  Decision: fit reflections with partiality ≥ 0.5, divided by it. 2° wedges not yet tried.
- **⟨J⟩.** `gamma_protein` ported with its licence (`protein.py`): γ matches cctbx to
  rounding, Σf²(1 + γ) to 0.2% (IT92 form factors from gemmi against cctbx's WK1995).
  The tabulated curve was not needed.
- **Lorentz-polarisation and detector efficiency** computed from the predicted beams match
  DIALS's `lp` and `qe` exactly, so predicted recordings carry them.
- **Noise model.** Background per pixel and foreground pixels per image by resolution,
  images spanned from σ_m/|ζ|: reproduces the snapshot's summation sigmas to within 4%
  in every shell, from either program.
- **Truth (Tier C, insulin).** Predicting the full 360° sweep from the snapshot, with
  summation intensities: merged ⟨I/σ⟩ = 2 at 1.44 Å (DIALS) and 1.43 Å (mxi) against 1.34
  recorded; CC½ = 0.3 at 1.31 and 1.30 Å against 1.26. Within the 0.15 Å threshold,
  conservative in every shell (⟨I/σ⟩ 0.55–0.97 of recorded).
- **Why conservative: profile fitting.** The reduction merges profile-fitted intensities.
  On the full sweep, mxi's profile-fitted variances are 0.13–0.2 of summation's beyond
  1.7 Å, and Var(I_prf − I_sum) ≈ Var(sum) − Var(prf) confirms the gain is real, as CC½
  (which ignores sigmas) also shows. DIALS reports a gain of only 1.3. Taking mxi's gain
  (`--intensities profile`) overshoots (⟨I/σ⟩ up to 1.8× recorded); the reduction gives
  part of it back. The truth lies between, so summation is the default. Calibrating the
  gain needs more Tier C crystals.
- **A finding for mxi:** on the full sweep, its profile-fitted intensities of strong
  reflections are 0.67–0.76 of the summation intensities beyond 1.7 Å (0.97 at 2–3 Å).
- **Distance.** The longest distance putting the CC½ limit 2% inside the nearest edge:
  152–156 mm for insulin (recorded at 170 mm, where 1.26 Å was only in the corners).
  Spot separation from the snapshot's spot size and the longest cell edge.
- **From RAPD 2:** it passed `-DIS_MIN`/`-DIS_MAX` from site parameters to BEST, rounded
  BEST's distance to the nearest 10 mm, and on BEST's "negative B" failure lowered the
  resolution and reran. NE-CAT's limits belong in the site file (M8).
- **Not done yet:** the fallback on spot counts when too few reflections integrate; the
  background's dependence on distance (per pixel ∝ 1/D² at fixed 2θ), so the prediction
  is for the snapshot's distance; the beamstop shadow; anisotropy (not from one wedge).

## Stage 3: dose, exposure and the plan

**Flux, beam and crystal (decided).** Flux at the sample, beam size and profile, and
crystal size come from the stream data at firing time. A site file supplies only defaults
for tests and for missing values. Without flux, no dose is reported and the plan says so.

**I/σ against photons.** For photons per degree g relative to the snapshot:

- Signal per observation: g · K · LP · ⟨J⟩ · exp(−2Bs²).
- Background: per pixel, times foreground pixels, times the frames the reflection spans
  (about rocking width / Δφ + 1). This is why wide frames lose (Pflugrath 1999).
- Merged ⟨I/σ⟩ ≈ per observation × √multiplicity, with multiplicity per shell from
  stage 1, averaged over the Wilson distribution.
- Damage is a decay averaged over the dose history, with two pluggable models:
  - B rising with dose, about 1 Å² per MGy (Kmetko et al. 2006; Bourenkov & Popov 2010);
  - a half-dose proportional to resolution, about 10 MGy per Å (Howells et al. 2009;
    Holton & Frankel 2010).

  They differ by about a factor of 3 at 2 Å, so the coefficient is a site parameter
  calibrated on NE-CAT data.

**Dose.** RADDOSE-3D (Zeldin, Gerstel & Garman 2013; Bury et al. 2018):

- Write an input with crystal, beam and wedge blocks, run the jar, and read its summary.
  Keywords, flags and output columns are to be confirmed against its user guide.
- Run it once at unit exposure: dose is linear in photons, so the optimiser scales it.
- Report the average diffraction-weighted dose, with the maximum alongside.
- It is AGPL and runs as a separate program; it is never bundled in this MIT package.
- A closed-form fallback (marked `source: analytic`) covers a missing Java or a timeout.

**Dose limits.** Defaults, each a setting; the native one is decided, the others are
starting values to calibrate:

| Case | Starting value | Basis |
| --- | --- | --- |
| Native, 100 K | min(30 MGy, 10 MGy × d in Å) | Owen et al. 2006; Howells et al. 2009 |
| Anomalous | 5 MGy | reported optima for sulfur SAD cluster at 4–5 MGy; specific damage at anomalous sites can begin from 0.5–2 MGy (Oliéric et al. 2007; Holton 2007) *(figures from abstracts, to confirm)* |
| Room temperature | 0.2 MGy | about half the 0.1–0.4 MGy half-doses reported at room temperature (Leal et al. 2013) |

**Optimisation**, in order:

1. **Oscillation:** about half the mosaicity (Mueller et al. 2012). Cap it so spots don't
   overlap (Dauter 1999), and floor it by frame rate and goniometer speed.
2. **Total range:** the larger of the safe-symmetry range plus a margin, and the range for
   the multiplicity aim. Native aim: multiplicity ≥ 3.5. Anomalous aim: 360° or more,
   with pair completeness ≥ 98%.
3. **Dose to spend:** the smaller of the limit and the dose that reaches the aimed I/σ at
   the aimed resolution. If the limit binds, solve for the resolution it allows and redo
   the distance once.
4. **Exposure and transmission:** the fastest exposure the hardware allows, attenuated to
   fit. Respect the count-rate cap, and keep frames strong enough to refine.

The output is a native plan and an anomalous plan, each saying what limited it.

### Stage 3 results (2026-12-20)

First version: `plan` (`src/rapd3_strategy/plan.py`), an analytic dose
(`src/rapd3_strategy/dose.py`) and, added the next day, RADDOSE-3D 5.1.1113 run as a
separate program (`src/rapd3_strategy/raddose.py`) and user-fixed choices.

- **Dose:** fluence over the irradiated face × photon energy × photoelectric mass
  absorption (from f'' by Cromer & Liberman, via gemmi) × the attenuation through the
  crystal's depth, for protein (H8 C5 N1.5 O1.2 S0.04 per residue, 1.35 g/cm³) and water
  in a solvent fraction (0.5). Top-hat or Gaussian beam; the crystal within the beam's full
  width. Water's absorption is within 4–5% of NIST's μ_en/ρ at 10–20 keV (Compton left
  out); a protein crystal takes 2560 photons/µm² per Gy at 12.4 keV, against Holton's
  (2009) rule of thumb of about 2000.
- **Photons per degree, g, relative to the snapshot** carry the calibration: the dose of a
  plan is g × the snapshot's transmission-seconds per degree × the range × the dose rate.
  So without a flux the resolution is still predicted at the snapshot's g.
- **Damage:** B at the mid-dose, B₀ + k·D/2, with k = 1 Å²/MGy by default (Kmetko et al.
  2006). With that k the insulin plans stop at 1.6–2 MGy: the best resolution comes near
  3 MGy, and the last 0.02 Å is not worth the dose. With k = 0.2 (about what the 10 MGy per
  Å half-dose implies at 1.3 Å) they spend 3–5 MGy and reach 1.20–1.22 Å. **k decides how
  much dose a plan spends, and the two literature models differ by about 5× here**: it
  needs calibrating at NE-CAT (M10).
- **Insulin check** (the record: 1 MGy per 360° sweep, beam matched to the crystal; no
  flux or sizes): the flux that makes the recorded collection 1 MGy (7.6 × 10¹¹ photons/s
  for 50 µm) gives back exactly the recorded 0.026 transmission-seconds per degree for a 1
  MGy full turn, and predicts CC½ = 0.3 at 1.28 Å (DIALS) or 1.29 Å (mxi) against 1.26 Å
  recorded; merged ⟨I/σ⟩ = 2 at 1.42 or 1.40 Å against 1.34 Å. The native plan reaches
  the same on the same dose over 32°.
- **Not checked yet:** a prediction at a higher dose. The dataset's four sweeps merged
  would be a 4 MGy truth (with damage in it); that needs sweeps 2–4 from Zenodo, about
  27 GB, and its own ask.
- **Placeholders** until NE-CAT supplies them: distance limits 100–1000 mm, shortest
  exposure 0.002 s, goniometer 90°/s, strongest attenuation 0.001, finest oscillation
  0.01°, collection time 300 s. Marked in the printed plan and in the JSON's
  `hardware.placeholders`.
- **RADDOSE-3D** (2026-12-20): found through `RADDOSE3D_JAR` and `RADDOSE3D_JAVA` or
  settings, never bundled; run once per wedge at a nominal exposure with a fixed seed
  (0.1–0.7 s a run); the plan falls back to the closed form, and says so, when it is
  missing or fails. Conventions: its beam is along z and the crystal turns about y, so our
  (along the spindle, across it, along the beam) is its (y, x, z); its flux is the flux
  after collimation, so a top hat is written as a collimated beam and a Gaussian as
  uncollimated. The dose compared with limits is its diffraction-weighted dose at the end
  of the wedge: equal to the average dose for an even beam, and meaningful for a Gaussian
  beam (whose tails reach the whole crystal, making the exposed-region average tiny) and
  for a crystal larger than the beam. Against the closed form: within 6% wherever the
  beam covers the crystal evenly (top hat or Gaussian, crystal smaller or matched, thick,
  7–18 keV); the closed form is 9% high for the insulin sweep (corners swing out of a
  matched beam as the cube turns), 2.5× high for a crystal larger than the beam turned 90°,
  and 1.35× high at the centre of a small Gaussian beam on a large crystal. So the
  insulin's recorded collection is 0.92 MGy by RADDOSE-3D, where the record says 1 MGy.
- **RADDOSE-3D's own example** (2026-12-21): its README's insulin example and its other
  examples publish inputs but no outputs. The only reference numbers are its regression
  test's (`GoldenRunTest.java`, golden files committed 2026-09-17): a 12 × 10 × 8 µm
  insulin crystal in a Gaussian beam, with and without photoelectron and fluorescence
  escape, at seed 20260917. Run through `raddose.run_input`, version 5.1.1113 reproduces
  both golden rows exactly, every column (`tests/test_raddose_reference.py`, which checks
  them to the test's own tolerances, 1e-5 and 1e-3 for single-voxel columns). The README's
  insulin example (100 µm cube, 20 × 70 µm Gaussian beam collimated to 100 µm, 2e12
  photons/s, 12.1 keV, 90° in 50 s) gives a diffraction-weighted dose of 10.56 MGy at the
  end (6.27 averaged over the wedge, 5.95 over the whole crystal, 37.5 at most), the same
  for any seed as it models no escape; the closed form gives 17.8 MGy, at the centre of a
  small Gaussian beam on a large turning crystal, as expected.
- **Fixed choices** (2026-12-20): oscillation, distance, start, range, exposure and
  transmission (`Fixed` in `PlanSettings`; the CLI's options of the same names). The rest
  is solved around them; costs are warned of (spots overlapping in rotation or on the
  detector, resolution off the edge, incomplete data, dose over the limit, outside the
  hardware); impossible sets are refused. The dose limit stays a limit, not a fixed value:
  a fixed exposure and transmission that exceed it are kept, with a warning.
- **Collection time** (2026-12-21): at most `max_time` a plan (300 s, a placeholder with
  the hardware limits). A weak beam's dose is held to what fits in it (noted, and reported
  as "collection time" when it binds); too many images for the fastest frames are widened,
  up to the spot-overlap cap; a fixed exposure or oscillation that runs over is kept and
  warned of. Without flux the snapshot's photons per degree are cut to fit.
- **Not done yet:** Compton and escape terms in the closed form;
  the count-rate cap; frames
  strong enough to refine; separate anomalous signal (the anomalous plan is predicted as
  merged data); a crystal larger than the beam rotating new volume into it; more than one
  turn; kappa.
- **Speed:** 2.5 s for insulin, 5 s when the distance and range are redone.

## Radiation sensitivity from a reference dataset

The user's aim (2026-12-18): take a reference collection from one crystal and use it to
predict how sensitive other crystals of the same kind will be, so a plan spends a measured
dose budget rather than a literature limit.

**What is measured.** At 100 K the B factor rises about linearly with dose (Kmetko et al.
2006), and the whole pattern fades with it. For one reflection of resolution d measured at
doses D₁ and D₂:

    ln(I₂ / I₁) = −a·(D₂ − D₁) − k·(D₂ − D₁) / (2d²)

where k is the rise in B per MGy (Å²/MGy) and a the loss not tied to resolution (per MGy).
Fitting k and a over all pairs, by resolution shell, gives the sample's sensitivity. A
dose budget follows from it: the intensity at resolution d halves at
D½(d) = ln 2 / (a + k / 2d²), and a plan can hold the loss at its target resolution to any
fraction chosen.

**The reference collection.** Decay must not be confused with the change of absorption and
scale with rotation, which a single 360° pass mixes into its scaling model. So the
reference measures the same angles more than once:

- three or more passes over the same range (360°, or a smaller range for high symmetry),
  each at the same low dose, so the same reflections are measured at rising doses and the
  linearity of the B rise can be checked;
- each pass strong enough to measure on its own, and the total chosen so the B rise is
  clearly measurable (a few Å²) but the crystal is not destroyed;
- flux, beam profile, crystal size and composition recorded with it (from the stream
  data), and the beam intensity monitored through the collection, so flux drift is not read
  as decay;
- the crystal left where it is between passes.

Each pass's average diffraction-weighted dose comes from RADDOSE-3D (M5).

**Without a second pass**, an existing single-pass run can still give a rough k from the
scaling program's B against batch, converted to dose. It is marked low confidence, since
absorption and decay are confounded there: in the first insulin sweep mxi's relative B
spans only −0.35 to +0.46 Å², over 1 MGy.

**A first reference already exists.** The insulin test dataset
([doi:10.5281/zenodo.8376818](https://doi.org/10.5281/zenodo.8376818)) is four full 360°
turns of one crystal at 1 MGy each, the beam matched to the crystal so the dose is even:
the same reflections at four doses, as the protocol asks. It can develop and test the
`sensitivity` fit before NE-CAT collects its own. Its 4 MGy in all may give only a small B
rise, which is itself a test of how small a rise the fit can measure.

**Using it.** `rapd3-strategy sensitivity unmerged.mtz --doses passes.json` fits k and a,
with uncertainties and the per-shell fit, and writes JSON with the schema id
`rapd3-strategy/sensitivity/1`. A library of these, one per kind of sample, is kept by
rapd3 (it names users' samples, so it stays out of this public repo). When a new crystal's
kind has a reference, stage 3 uses its k and a for the dose budget, with the literature
limits as the fallback and as a sanity bound. Room-temperature and anomalous (site-specific)
damage need their own references; specific damage is not captured by k.

**Checked by:** a later pass of the reference crystal, held out of the fit, predicted within
its error; then a second crystal of the same kind, whose decay is predicted from the first
crystal's k within 30% (to be confirmed once the spread between crystals is seen).

**Open:** how a "kind of sample" is named (the user's label, the protein's sequence, or
the project); whether the beamline records the beam intensity through a collection; how
much k varies between crystals of one kind.

## Validation

Each stage is checked against RAPD 2's recorded BEST strategies. BEST is a yardstick, not
the truth: the real test is a snapshot followed by a full data set.

| Tier | Contents | Size | Tests |
| --- | --- | --- | --- |
| A | recorded strategies only | about 500 | resolution, distance and dose against BEST |
| B | the snapshots, re-indexed | 100–200 | geometry and exposure against BEST, same input |
| C | snapshot plus a full run, reduced | 50–100 | predictions against what was achieved |

The benchmark set, its paths and the export script stay in NE-CAT's private site
configuration; only aggregate results are published here. A first Tier C case already
exists: the insulin set the fixtures come from.

Proposed thresholds, to be tuned after the first run:

| Stage | Metric | Threshold |
| --- | --- | --- |
| 1 | sampled against exact completeness | within 0.3% |
| 1 | predicted against achieved completeness for the planned range | within 1% in 95% of cases |
| 1 | our minimal range against BEST's | no more than BEST's + 5° in 90% of cases |
| 2 | B and resolution recovered from simulated data | ±2 Å², ±0.05 Å |
| 2 | predicted against achieved resolution (Tier C) | median within 0.15 Å, 90% within 0.3 Å |
| 2 | resolution and distance against BEST | within 0.2 Å, and 10% or 15 mm, in 80% of cases |
| 3 | RADDOSE-3D's own reference runs | reproduced (done: every column, to its own tolerance) |
| 3 | analytic dose against RADDOSE-3D | within 25% |
| 3 | predicted against achieved outer-shell I/σ (Tier C) | ratio 0.75–1.33 in 80% of cases |
| 3 | dose and hardware limits | never exceeded (property test) |

Start angles are not compared with BEST's: many are equivalent, and RAPD 2's angles are in
another frame.

## M1 results (2026-12-18)

- **Truth test.** Against the full 360° insulin run, the predicted range for 99%
  completeness over 36 starts is off by 0.0° on average (1.0° RMS, 3.8° worst) native,
  and 0.2° (0.9°, 2.6°) anomalous. Mean completeness bias is −0.1%. Module gaps were the
  missing piece: without them predictions were 1.6% optimistic.
- **Partiality at range ends** (`least_measured` 0.6) is modelled but not tested by the
  truth, which cuts the full run by centroid; a real partial-range collection is needed.
- **Gap margin** 2 px, chosen on the same data; every EIGER, EIGER2, PILATUS (to PILATUS3)
  and PILATUS4 model is recognised from its pixel and image sizes, as dxtbx does.
- **Speed.** 0.2 to 0.8 s for any cell, from sampling about 10,000 unique reflections when
  there are more, and a sweep whose work is one entry per unique reflection and start.
- **Policy refinement.** Choosing the start purely for the likely symmetry made the safe
  range long (insulin hR: 112° for R3). The start is now the one with the shortest safe
  range among those that finish the likely symmetry within max(2°, 10%) of its best
  (79°, with 23 complete at 27° instead of 25.4°).
- **Wedges.** The insulin wedges' crystal models differ by 1.5° (refined separately);
  the program warns and uses the first.

## How RAPD 2 used BEST (read 2026-12-18)

RAPD 2's index pipeline runs BEST twice for each snapshot, native and anomalous (`-a`),
on BEST's own files exported from the indexing. What matters for the benchmark:

- **Options:** complexity `-e none` and crystal shape `-sh 2.0` by default; the aimed
  resolution `-r` and multiplicity `-R` when the user set them; the snapshot's
  transmission `-Trans`; site minimums for oscillation width `-w` and exposure `-M`;
  distance limits `-DIS_MIN` and `-DIS_MAX`; and for EIGER and Pilatus detectors
  `-low never` and radiation susceptibility `-su 1.0`.
- **Dose rate:** given as `-GpS`, in Gy per second, from RADDOSE version 2 (not
  RADDOSE-3D), computed from the site's flux and beam size. When RADDOSE failed or the site
  lacked those values, RAPD 2 passed a placeholder of 100,000 Gy/s (500,001 for ribosome
  crystals). Exposure, transmission and dose in those strategies rest on the placeholder,
  so the export must record whether RADDOSE succeeded, and only those that did are
  compared on exposure and dose.
- **Second runs:** `-p` with an earlier strategy when BEST was rerun.
- **Fallback:** Mosflm's strategy when BEST was missing.
- **Mini-kappa:** XOalign ran when the image header gave mini-kappa angles, to propose
  kappa and phi settings that align crystal axes. This is the starting point for M7.

## Interfaces

| Command | Purpose |
| --- | --- |
| `geometry` | exists; gains the stage 1 options above, `--space-group`, `--policy`, `--evaluate` |
| `resolution` | `.expt` + `.refl` → fit, shells, resolution, distance |
| `dose` | write, run or read RADDOSE-3D → dose rate |
| `exposure` | geometry and resolution JSON + beam and crystal → plans |
| `plan` | all stages in one run |
| `schema` | print the JSON Schemas |

- All commands take `--site FILE.toml` for beamline limits. This repo holds only an example
  with invented values.
- Every JSON output carries `"schema": "rapd3-strategy/<stage>/<n>"`, the version, inputs,
  settings and warnings.
- Adding an optional field keeps the schema number; any other change bumps it.
- Output is deterministic (fixed seeds, no timestamps).
- Exit codes: 0 for a plan, 3 for "no strategy possible" (with the reason), 2 for usage,
  1 for failure.

**In rapd3.** rapd3 calls rapd3-strategy as a separate program through a wrapper, as for
every program it runs. RADDOSE-3D gets its own wrapper, so rapd3 knows which workers have
Java. A `characterise` pipeline runs on a completed snapshot:

1. mxi index and refine;
2. `geometry` at a provisional resolution, sent at once as progress;
3. mxi integrate;
4. `resolution`, the dose, then `exposure`.

Its summary is a new `characterise/1` in rapd3's contract.

## Dependencies and CI

- **Core:** numpy, gemmi and msgpack.
- **Optional extra:** h5py and hdf5plugin, for masks and mxi's own files.
- **RADDOSE-3D:** found through `--raddose3d-jar` or an environment variable; its version
  is pinned and recorded.
- **CI:** the present matrix, plus:
  - schema validation of every output;
  - small `.refl` fixtures from DIALS and mxi;
  - a stand-in `java` with a recorded RADDOSE-3D summary;
  - one optional job with real Java;
  - the private benchmark on NE-CAT's own runner.

## Milestones

| # | Milestone | Done when |
| --- | --- | --- |
| M0 | Publish | Repo public with CI green (done); geometry JSON carries its schema id; RAPD 2's BEST use read (done) |
| M1 | Stage 1 hardening (done 2026-12-18) | Gaps, ζ cut, d-max, sampling, both wedges, policy, multiplicity and `--evaluate`; under 1 s for any cell; within 1% of the full insulin run |
| M2 | Input spike (done 2026-12-19, for 1° wedges) | 1° and 2° wedges integrated by DIALS and mxi; `.refl` reader works on both; partiality handling decided |
| M3 | Stage 2 (first version 2026-12-19) | Synthetic recovery and self-check tests pass; insulin snapshot resolution within 0.15 Å of the full reduction |
| M4 | Benchmark v1 (alongside M1–M3) | Tiers A–C frozen, privately held; the harness writes a report |
| M5 | Dose (done 2026-12-21) | RADDOSE-3D's reference runs reproduced (done); fallback within 25% (within 6% for an even beam; not for a crystal larger than the beam) |
| M6 | Exposure and `plan` (first version 2026-12-20) | Native and anomalous plans; limits never exceeded; a full run under 5 s |
| M7 | Kappa | Kappa and phi choice, and second sweeps, within the goniometer's limits |
| M8 | rapd3 integration | Wrappers, `characterise` pipeline and summary |
| M9 | Validation campaign | Thresholds met, and a test at the beamline on standard crystals |
| M10 | Radiation sensitivity (after M5) | Reference-collection protocol agreed; `sensitivity` fits k and a with errors on a multi-pass collection; a held-out pass predicted within its error; stage 3 uses a reference's budget when there is one |

## Risks

- **Flux:** the dose is proportional to it, and it comes from the stream data, so its
  calibration matters most.
- **Single 1° frames** may not give usable partialities or mosaicity; M2 decides.
- **Old snapshot images** may be gone, leaving Tier B thin.
- **Damage coefficients** in the literature disagree by about a factor of 3; measured
  references (M10) are the answer, but only for kinds of sample that have one.
- **Pseudo-symmetry** can mislead the `likely` policy; `safe` sets the range for that
  reason.
- **The rapd3 time budget:** the strategy's share should stay under about 5 s.

## Open questions

1. Which ⟨J⟩ curve: decide on the benchmark.
2. The anomalous and room-temperature dose defaults (the native one is decided; starting
   values of 5 and 0.2 MGy are in), and the damage coefficient k (1 Å²/MGy for now).
3. The exact stream-data fields for flux, beam size and crystal size.
4. The mini-kappa's limits and shadow, for the kappa search.
5. For M10: how a kind of sample is named, whether the beam intensity is recorded through a
   collection, and how a reference collection is requested at the beamline.
6. NE-CAT's hardware limits: detector distance, frame rate, goniometer speed, attenuation
   and oscillation steps, and the collection-time limit (placeholders until then).

## References

- Bourenkov & Popov (2006) Acta Cryst. D62, 58–64.
- Bourenkov & Popov (2010) Acta Cryst. D66, 409–419.
- Bury et al. (2018) Protein Sci. 27, 217–228.
- Dauter (1999) Acta Cryst. D55, 1703–1717.
- Diederichs (2010) Acta Cryst. D66, 733–740.
- Fischer, Polikarpov & Craievich (2004) Protein Sci. 13, 2825–2828.
- Holton (2009) J. Synchrotron Rad. 16, 133–142.
- Holton & Frankel (2010) Acta Cryst. D66, 393–408.
- Hubbell & Seltzer, X-Ray Mass Attenuation Coefficients, NIST Standard Reference
  Database 126.
- Howells et al. (2009) J. Electron Spectrosc. 170, 4–12.
- Kmetko et al. (2006) Acta Cryst. D62, 1030–1038.
- Leal et al. (2013) J. Synchrotron Rad. 20, 14–22.
- Mueller, Wang & Schulze-Briese (2012) Acta Cryst. D68, 42–56.
- Owen, Rudiño-Piñera & Garman (2006) PNAS 103, 4912–4917.
- Pflugrath (1999) Acta Cryst. D55, 1718–1725.
- Popov & Bourenkov (2003) Acta Cryst. D59, 1145–1153.
- Winter, Aragão & Bertram (2023) Zenodo, doi:10.5281/zenodo.8376818 (the insulin test
  data).
- Zeldin, Gerstel & Garman (2013) J. Appl. Cryst. 46, 1225–1230.
