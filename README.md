# rapd3-strategy

rapd3-strategy works out how to collect a macromolecular crystallography data set from a
snapshot of the crystal: where to start the rotation, how far to rotate, and later how far
away to put the detector and how hard to expose. It is written by NE-CAT for
[rapd3](https://github.com/APS-24ID/rapd3), the rebuild of RAPD at APS beamlines 24-ID-C
and 24-ID-E, and is open source so that it can be checked and used anywhere.

It starts from a snapshot indexed by [DIALS](https://dials.github.io) (a `.expt` file) and
needs only Python, [numpy](https://numpy.org) and [gemmi](https://gemmi.readthedocs.io).

**Status:** stage 1, the geometry, works. Stages 2 and 3 are planned.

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
2. **Resolution and detector distance** (planned). The resolution the crystal diffracts to,
   from how I/σ(I) falls off with resolution in the snapshot, and the detector distance
   that records it.
3. **Exposure and transmission** (planned). Exposure time and transmission that give the
   wanted I/σ(I) within a dose limit, with the dose from
   [RADDOSE-3D](https://github.com/GarmanGroup/RADDOSE-3D).

Each stage is checked against the strategies RAPD 2 recorded from BEST at NE-CAT. The
full plan, with decisions taken so far, is in [docs/plan.md](docs/plan.md).

## Install and run

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/APS-24ID/rapd3-strategy
cd rapd3-strategy
uv sync
uv run rapd3-strategy geometry indexed.expt --d-min 2.0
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
- **Later:** each stage against the strategies BEST gave RAPD 2 for the same snapshots.

## Development

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
```

## Licence

MIT, © 2026 Cornell University. See [LICENSE](LICENSE).
