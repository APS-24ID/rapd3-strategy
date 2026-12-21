# rapd3-strategy

rapd3-strategy works out how to collect a macromolecular crystallography data set from a
snapshot of the crystal: where to start the rotation, how far to rotate, and later how far
away to put the detector and how hard to expose. It is written by NE-CAT for
[rapd3](https://github.com/APS-24ID/rapd3), the rebuild of RAPD at APS beamlines 24-ID-C
and 24-ID-E, and is open source so that it can be checked and used anywhere.

It starts from a snapshot indexed by [DIALS](https://dials.github.io) (a `.expt` file) and
needs only Python, [numpy](https://numpy.org) and [gemmi](https://gemmi.readthedocs.io);
reading mxi's `.rflx` reflection files also needs h5py and hdf5plugin
(`pip install 'rapd3-strategy[rflx]'`).

**Status:** stage 1, the geometry, works; stage 2, resolution and detector distance, works
and is checked against one crystal; stage 3, exposure and dose, has a first version, with
the dose from RADDOSE-3D where it is installed and from a closed form otherwise. The beamline's hardware limits are placeholders until NE-CAT
supplies its own.

## Test data

The tests and the insulin example use data from a public dataset recorded at Diamond Light
Source, beamline I04, on a DECTRIS EIGER2 16M, and shared under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> Winter, G., Aragão, D. & Bertram, F. (2023). *Four sweep cubic insulin data set recorded
> using dose mode (1MGy / scan) on Diamond Light Source beamline i04*. Zenodo.
> [doi:10.5281/zenodo.8376818](https://doi.org/10.5281/zenodo.8376818)

Only small files derived from its first sweep (`ins10_1`) are in this repository; the
images are on Zenodo. [tests/fixtures/README.md](tests/fixtures/README.md) says how each
file was made. Please cite the dataset if you use them.

## Stages

1. **Geometry** (done). Completeness, native and anomalous, against start angle and
   rotation range, from the crystal's orientation, symmetry and cell; the smallest range
   that reaches a target completeness, and the best start for it.
2. **Resolution and detector distance** (first version). The resolution the crystal
   diffracts to, from how intensity falls off with resolution in the snapshot, and the
   detector distance that records it.
3. **Exposure and dose** (first version). Oscillation, total rotation, the dose to spend
   within a dose limit, and the exposure and transmission that deliver it, for a native
   and an anomalous plan, around any choices the user fixes. The dose comes from
   [RADDOSE-3D](https://github.com/GarmanGroup/RADDOSE-3D) when it is installed (it is
   run as a separate program, never bundled), else from a closed form.

Each stage is checked against the strategies RAPD 2 recorded from BEST at NE-CAT. The
full plan, with decisions taken so far, is in [docs/plan.md](docs/plan.md).

## Install and run

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/APS-24ID/rapd3-strategy
cd rapd3-strategy
uv sync
uv run rapd3-strategy geometry indexed.expt --d-min 2.0
uv run rapd3-strategy resolution integrated.expt integrated.refl
uv run rapd3-strategy plan integrated.expt integrated.refl --snapshot-exposure 0.0026 \
    --flux 7.6e11 --beam 50 50 --crystal 50 50 50
```

It prints a table and a recommended start and range, and writes everything it worked out
to `strategy_geometry.json` (`--json` to change; the schema is
`rapd3-strategy/geometry/1`). Other options:

| Option | Meaning |
| --- | --- |
| `--target 0.99` | Target completeness |
| `--d-max D` | Low-resolution limit, Å (for a beamstop shadow) |
| `--step 1` | Step between start angles tried, degrees |
| `--policy safe` | Symmetry to plan for: `safe`, `likely` or `given` (see below) |
| `--space-group SG` | The space group, when it is known |
| `--distance D` | Plan for the detector at D mm instead of the snapshot's distance |
| `--evaluate START RANGE` | Also report completeness, multiplicity and shells for this range |
| `--experiment N` | Use only this experiment (wedge) of the `.expt` |
| `--ideal-detector` | Count every diffracted beam, wherever it goes |
| `--no-gaps`, `--gap-margin 2` | Ignore module gaps; pixels lost at each module's edge |
| `--least-measured 0.6` | Fraction of a reflection's rocking curve a range must hold |
| `--sigma-m S` | Mosaicity, degrees (default: from the `.expt`) |
| `--min-zeta Z` | Drop reflections this near the rotation axis (off by default) |
| `--max-units 10000` | Above this many unique reflections, estimate from a sample |

Angles are those of the scanning axis in the goniometer's own frame: a start of 30° means
the scanning axis at 30°. It takes 0.2 to 0.8 s for any cell.

## How the geometry stage works

1. Read the crystal (its A matrix and space group), beam, goniometer, detector and
   mosaicity from every experiment (wedge) of the `.expt`, in DIALS's frame and
   conventions. If the wedges' crystal models agree within 0.5° they are averaged;
   otherwise the first is used, with a warning to refine them together.
2. List every reciprocal-lattice point out to `--d-min`, and solve for the two angles of
   the scanning axis at which each meets the Ewald sphere. Points that never do are in the
   blind region near the axis. Keep the diffracted beams that land on a detector module:
   gaps between modules (6.9% of an EIGER2 16M) are worked out from the pixel and image
   sizes, for every EIGER, EIGER2, PILATUS (to PILATUS3) and PILATUS4 model.
3. Map every reflection to its symmetry-unique one: with Friedel mates merged (native), and
   with them kept apart (anomalous). Above about 10,000 unique reflections, a sample of
   them stands for the rest (standard error about 0.1% at 99% completeness).
4. For each start angle, find for each unique reflection the rotation it needs before any
   of its mates is recorded, with at least 60% of its rocking curve inside the range. The
   completeness of a range is the fraction that need no more.

When even a full turn falls short of the target (the blind region, or a detector too small
for `--d-min`), the range reported is the one reaching the target fraction of what a full
turn records, and the JSON says `"target_reached": false`.

### When the symmetry is not certain

A snapshot of one or two narrow wedges has too few symmetry-related reflections to settle
the symmetry. From two 1° wedges of a cubic insulin crystal, DIALS recommended the
rhombohedral lattice hR; mxi leaves a snapshot in P1. So rapd3-strategy works out every
symmetry the crystal might have:

- `indexed`: the point group of the space group in the `.expt`;
- `metric-lowest` and `metric-highest`: the lowest and highest point groups of the cell's
  metric symmetry (23 and 432 for a cubic cell), with how far the cell is from it;
- `given`: the space group from `--space-group`, placed on the lattice;
- P1, when the snapshot's frames are too close together to judge the symmetry.

It then recommends a start and range by a policy:

- the **likely** symmetry is the given one, else the metric-lowest one when the cell fits
  it within 1%, else the indexed one;
- the **safe** symmetry is the given one, else P1 for consecutive frames, else the lower of
  the indexed and likely ones.

The default policy, `safe`, plans the range for the safe symmetry and chooses the start for
the likely one: among the starts from which the likely symmetry is complete nearly as soon
as it can be, the one needing the least rotation for the safe one. The output says where
each symmetry becomes complete, so collection can stop early once the symmetry is known.
A range complete in a group is complete in any group containing it, so the safe range is
never short.

## Example: insulin

Cubic insulin (I2₁3, a = 78 Å) from the [test dataset](#test-data)
([doi:10.5281/zenodo.8376818](https://doi.org/10.5281/zenodo.8376818)), indexed by DIALS
from two 1° wedges 90° apart, at 2.0 Å, target 99%:

| Indexed as | Point group | Native: range for 99% | Anomalous: range for 99% |
| --- | --- | --- | --- |
| hR (R3, indexed) | 3 | 71.2° | 152.2° |
| hR (metric-lowest) | 23 | 25.4° | 37.3° |
| hR (metric-highest) | 432 | 17.9° | 20.1° |
| cI (I23, indexed) | 23 | 25.7° | 37.2° |

From the hR snapshot, the recommendation for native data is to start at 101° and rotate
78.9°, planned for R3. From that start the data are complete at 27.0° if the crystal is
cubic. The two snapshots are in [tests/fixtures](tests/fixtures).

## How the resolution stage works

`rapd3-strategy resolution integrated.expt integrated.refl` takes the snapshot's
integrated reflections, from DIALS (`.refl`) or mxi (`.rflx`), and the integrated `.expt`
(for the mosaicity and the degrees per image).

1. Correct each summation intensity for Lorentz-polarisation, detector efficiency and
   partiality (reflections with at least half their intensity recorded), and fit
   ⟨I⟩ = K ⟨J⟩ exp(−B/2d²) over equal-count shells, where ⟨J⟩ is the average intensity of
   a protein, ported from cctbx (Popov & Bourenkov 2003). Ice rings are left out where the
   background shows them.
2. Model each measurement's variance from the snapshot: the spot's counts, the background
   per pixel by resolution, the foreground pixels per image and the images a spot spans
   (from the mosaicity and the reflection's ζ), and 2% of the intensity as systematic
   error. The model is checked against the snapshot's own sigmas, shell by shell.
3. Predict every recording of every unique reflection in the planned sweep (stage 1's
   prediction; 360° from 0° by default, `--start`, `--range`, `--oscillation`,
   `--exposure`), draw true intensities from Wilson statistics about the fit, and merge in
   the likely point group: merged ⟨I/σ⟩ and CC½ by shell.
4. Report three limits (the snapshot's own ⟨I/σ⟩ = 1 per reflection, the predicted merged
   ⟨I/σ⟩ = 2, the predicted CC½ = 0.3), each predicted limit with its range for B ± 1σ,
   and choose the longest detector distance that puts the CC½ limit 2% inside the nearest
   detector edge, within `--distance-limits` (a beamline sets its own) and with spots
   kept apart.

It writes `strategy_resolution.json` (schema `rapd3-strategy/resolution/1`).

**Summation or profile fitting.** The reduction merges profile-fitted intensities, which
for weak spots are far more precise than summation; but how much more depends on the
integration program, and the reduction gives part of it back. The default, `summation`,
is conservative and gives the same answer from DIALS and mxi. `--intensities profile`
takes the gain the snapshot's own profile fitting reports, and with mxi is optimistic.

## How the plan works

`rapd3-strategy plan integrated.expt integrated.refl` runs stage 2, then stage 1 at the
distance stage 2 chose, then:

1. **Oscillation:** half the mosaicity (Mueller et al. 2012), narrower if spots of
   neighbouring orders would overlap in rotation (Dauter 1999), no finer than the hardware.
2. **Range:** the symmetry's range for 99% completeness plus 5°, widened until the
   multiplicity reaches 3.5 (native; `--multiplicity`); a full turn for anomalous data.
3. **Dose:** the photons per degree, relative to the snapshot's, set the merged signal
   (stage 2 predicts it); the flux, beam and crystal convert them to dose. Damage raises B
   by 1 Å² per MGy (`--b-per-mgy`; Kmetko et al. 2006), taken at half the plan's dose. The
   plan spends the least dose that comes within 0.02 Å of the best resolution its dose
   limit allows, or that reaches `--aim`.
4. **Exposure and transmission:** the shortest exposure the hardware allows, attenuated to
   deliver that dose; full transmission and longer exposures if the beam is too weak; wider
   images if it is too strong even fully attenuated.
5. **Collection time:** at most 300 s a plan (`--max-time`; 0 for no limit). A weak beam
   gets the dose that fits in that time; too many images for the fastest frame rate get
   wider ones, as far as keeps spots apart. A fixed exposure or oscillation that runs over
   is kept, with a warning.
6. If the resolution moved, the distance and range are worked out once more.

The beam and crystal come from the collection stream: `--flux` (photons/s at the sample at
full transmission), `--beam W H` (µm along and across the spindle; `--beam-profile tophat`
or `gaussian`, W and H then its FWHM), `--crystal X Y Z` (µm along the spindle, across it,
and along the beam; default matched to the beam), `--energy` (default the snapshot's) and the snapshot's
own `--snapshot-exposure` and `--snapshot-transmission`. Without a flux no dose is computed
and the plan keeps the snapshot's photons per degree.

**Fixed choices.** `--oscillation`, `--distance`, `--start`, `--range`, `--exposure` and
`--transmission` fix a choice; the plan solves the rest around it (in the API, `Fixed` in
`PlanSettings`, so the collection stream can set them too). A fixed 0.1° oscillation still
gets the exposure and transmission that keep the dose within its limit. Fixed values are
marked `(fixed)` in the printed plan and listed in the JSON, and kept even when they cost
something, with a warning naming the cost: spots overlapping in rotation or on the
detector, resolution lost off the detector's edge, data left incomplete, a dose over the
limit, or a value outside the hardware's limits. Values that cannot hold together (an
oscillation wider than the range, a transmission above 1, a range over a full turn, a
value of 0) are refused with the reason.

**Dose.** With `--dose-model auto` (the default), from
[RADDOSE-3D](https://github.com/GarmanGroup/RADDOSE-3D) (Zeldin, Gerstel & Garman 2013;
Bury et al. 2018) when it can run, else from the closed form; the output says which.
RADDOSE-3D is AGPL and is never bundled: give its jar with `--raddose3d-jar` or
`RADDOSE3D_JAR`, and java with `--raddose3d-java` or `RADDOSE3D_JAVA` (default `java` on
the PATH). It runs once per plan's wedge with a fixed seed (`--raddose3d-seed`, 1), so runs
repeat, and the dose compared with the limit is its diffraction-weighted dose at the end of
the wedge, with the wedge's average and the maximum alongside. The closed form gives the
average dose over the irradiated volume from the fluence, the photon energy and the
crystal's photoelectric absorption (from its elements' f'', for protein and water in the
solvent fraction given), with the attenuation through its depth; it leaves out Compton
scattering, escape and the crystal turning in the beam.

**Dose limits**, each a setting (`--dose-limit` overrides):

| Case | Default | Basis |
| --- | --- | --- |
| Native, 100 K | min(30 MGy, 10 MGy × d in Å) | Owen et al. 2006; Howells et al. 2009 |
| Anomalous, 100 K | 5 MGy (or the native limit, if lower) | sulfur SAD works best near 4–5 MGy; specific damage at anomalous sites can begin earlier |
| Room temperature | 0.2 MGy | room-temperature half-doses of 0.1–0.4 MGy (Leal et al. 2013) |

**Hardware: placeholders.** The detector distance limits (100–1000 mm), the shortest
exposure (0.002 s), the goniometer's top speed (90°/s), the strongest attenuation (0.001),
the finest oscillation (0.01°) and the collection-time limit (300 s) are placeholders
until NE-CAT supplies its own; the printed plan and the JSON (`hardware.placeholders`) say
so. Each has an option.

It writes `strategy_plan.json` (schema `rapd3-strategy/plan/1`). A run takes 2.5 s, or 5 s
when the dose moves the resolution and the distance and range are redone.

## How it is checked

- **Against a real collection.** The insulin crystal's full 360° run (the first sweep of
  the [test dataset](#test-data)) records what each
  range would have given. Over 36 start angles, the predicted range for 99% completeness
  differs from the recorded one by 0.0° on average, 1.0° RMS and 3.8° at worst, native
  (anomalous: 0.2°, 0.9° and 2.6°). The best range is 25.5° predicted against 25.6°
  recorded (anomalous 37.6° against 37.2°). Without the module gaps, predictions were
  1.6% too optimistic. `scripts/observed_completeness.py` makes the truth from an
  unmerged MTZ.
- **Prediction against DIALS.** For the insulin snapshot, DIALS 3.21 predicts 1,017,951
  reflections to 1.2 Å in a full turn on its detector (which reaches 1.35 Å at its nearest
  edge). rapd3-strategy predicts the same number, at angles within 0.0001°.
- **Known ranges.** For crystals built from a cell with a symmetry axis along the spindle,
  the smallest range for a complete native data set matches Dauter (1999) *Acta Cryst.*
  D55, 1703–1717: 180° for P1 and for a two-fold along the spindle, 90° for 222 and 4,
  60° for 3 and 6, 45° for 422, 30° for 622.
- **Unique reflections against gemmi**, native and anomalous, for space groups from every
  crystal system; **sampling against enumeration**; and the sweep against a direct count.
- **Resolution against a real collection.** From two 1° wedges of the insulin sweep,
  integrated by DIALS or by mxi, stage 2 predicts the merged statistics of the whole 360°
  sweep:

  | | merged ⟨I/σ⟩ = 2 | CC½ = 0.3 |
  | --- | --- | --- |
  | recorded (mxi, multiplicity 40) | 1.34 Å | 1.26 Å |
  | predicted from the DIALS snapshot | 1.44 Å | 1.31 Å |
  | predicted from the mxi snapshot | 1.43 Å | 1.30 Å |

  Merged ⟨I/σ⟩ is predicted at 0.55 to 0.97 times what was recorded in every shell, and
  CC½ never above it: conservative, by 0.05 to 0.1 Å. (These use the sweep's own detector;
  `resolution` itself predicts the crystal's limit as if the detector caught everything,
  1.30 and 1.28 Å.) The falloff fitted to the snapshot, B = 16 Å², agrees between the two
  programs, and the noise model reproduces the snapshot's sigmas to within 4%. The
  recommended distance is 152–156 mm, against the 170 mm the sweep was recorded at, where
  1.26 Å was reached only in the detector's corners.
- **The protein curve against cctbx:** γ to rounding, ⟨J⟩ within 0.2%; Lorentz-polarisation
  and detector efficiency exactly as DIALS computes them.
- **Dose and plan against the insulin sweep.** The sweep was recorded at 1 MGy over 360°
  with the beam matched to the crystal (0.0026 s per 0.1° image at full transmission, 13.0
  keV); the record gives no flux or sizes. The flux that makes that collection 1 MGy
  (7.6 × 10¹¹ photons/s for a 50 µm beam, a likely value for the beamline) gives back,
  for a 1 MGy full-turn plan, exactly the recorded photons per degree, and a predicted
  CC½ = 0.3 at 1.28 Å (DIALS snapshot) or 1.29 Å (mxi) against 1.26 Å recorded. On the
  same 1 MGy the native plan, 32° to multiplicity 3.6, reaches 1.30–1.31 Å: the dose is
  the budget, not the range.
- **RADDOSE-3D against the closed form** (5.1.1113; 1e12 photons/s, 12.4 keV unless
  given; the closed form's dose over RADDOSE-3D's diffraction-weighted dose at the end):

  | Case | Ratio |
  | --- | --- |
  | insulin: top hat matched to a 50 µm crystal, 13 keV, 360° | 1.09 |
  | the same over the native plan's 32° | 1.06 |
  | top hat matched to a 50 µm cube, still | 1.03 |
  | Gaussian matched to a 50 µm cube, still | 0.96 |
  | 30 µm crystal in a 100 µm beam, top hat / Gaussian, still | 1.03 / 1.03 |
  | 100 × 100 × 50 µm crystal in a 20 µm top hat, still | 1.03 |
  | the same turned 90° | 2.48 |
  | the same in a 20 µm Gaussian, still | 1.35 |
  | 50 µm beam on a 200 µm-thick crystal | 1.03 |
  | 7 keV / 18 keV | 1.00 / 1.05 |

  Within 6% wherever the beam covers the crystal evenly; the closed form overestimates a
  crystal larger than the beam that turns new volume into it, and the centre of a Gaussian
  beam's footprint. The tests repeat this where RADDOSE-3D is installed and skip it
  otherwise (CI has no RADDOSE-3D).
- **RADDOSE-3D's own reference runs.** Its examples publish no outputs; its regression
  test's two golden runs (a small insulin crystal, with and without escape) are
  reproduced through this package's wrapper in every column, to the test's own tolerances.
- **Dose against references:** photoelectric absorption of water within 4–5% of NIST's
  energy absorption at 10–20 keV (the rest is Compton scattering); 2560 photons/µm² per Gy
  at 12.4 keV in a protein crystal, against Holton's rule of thumb of about 2000.
- **Limits never exceeded:** for beams 1000 times weaker and 100 times stronger, every plan
  keeps within its dose limit and the hardware's.
- **Later:** each stage against the strategies BEST gave RAPD 2 for the same snapshots;
  the dose against RADDOSE-3D.

## Development

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
```

## Licence

MIT, © 2026 Cornell University. See [LICENSE](LICENSE).
