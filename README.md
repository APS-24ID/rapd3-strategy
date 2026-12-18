# rapd3-strategy

rapd3-strategy works out how to collect a macromolecular crystallography data set from a
snapshot of the crystal: where to start the rotation, how far to rotate, and later how far
away to put the detector and how hard to expose. It is written by NE-CAT for
[rapd3](https://github.com/APS-24ID/rapd3), the rebuild of RAPD at APS beamlines 24-ID-C
and 24-ID-E, and is open source so that it can be checked and used anywhere.

It starts from a snapshot indexed by [DIALS](https://dials.github.io) (a `.expt` file) and
needs only Python, [numpy](https://numpy.org) and [gemmi](https://gemmi.readthedocs.io).

**Status:** stage 1, the geometry, works. Stages 2 and 3 are planned.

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

It prints a table and writes everything it worked out to `strategy_geometry.json`
(`--json` to change). Other options:

| Option | Meaning |
| --- | --- |
| `--target 0.99` | Target completeness |
| `--step 1` | Step between start angles tried, degrees |
| `--assume indexed` | Symmetry to collect for: `indexed`, `metric-lowest` or `metric-highest` (see below) |
| `--ideal-detector` | Count every diffracted beam, not only those that meet the detector |
| `--tolerance 0.03` | Relative tolerance on the cell when finding its metric symmetry |
| `--experiment 0` | Which experiment of the `.expt` to use, when it holds several |

Angles are those of the scanning axis in the goniometer's own frame: a start of 30° means
the scanning axis at 30°.

## How the geometry stage works

1. Read the crystal (its A matrix and space group), beam, goniometer and detector from the
   `.expt`, in DIALS's frame and conventions.
2. List every reciprocal-lattice point out to `--d-min`, and solve for the two angles of
   the scanning axis at which each meets the Ewald sphere. Points that never do are in the
   blind region near the axis. Keep the diffracted beams that meet a detector panel
   (gaps between modules are not modelled yet).
3. Map every reflection to its symmetry-unique one: with Friedel mates merged (native), and
   with them kept apart (anomalous).
4. For each start angle, find for each unique reflection the rotation it needs before any
   of its mates is recorded. The completeness of a range is the fraction that need no
   more; the smallest range reaching the target is read off the sorted needs exactly.

A reflection counts as recorded when the centre of its rotation falls inside the range;
partiality at the ends of the range is not modelled. When even a full turn falls short of
the target (the blind region, or a detector too small for `--d-min`), the range reported
is the one reaching the target fraction of what a full turn records, and the JSON says
`"target_reached": false`.

### When the symmetry is not certain

A snapshot of one or two narrow wedges has too few symmetry-related reflections to settle
the symmetry. From two 1° wedges of a cubic insulin crystal, DIALS recommended the
rhombohedral lattice hR, because its check of agreement between reflections related by the
cubic symmetry rested on too few of them. So rapd3-strategy reports a strategy for each
symmetry the crystal might have:

- `indexed`: the point group of the space group in the `.expt`;
- `metric-lowest`: the lowest point group of the cell's metric symmetry (23 for a cubic
  cell, 4 for a tetragonal one, and so on);
- `metric-highest`: all rotations of the metric symmetry (432 for a cubic cell).

It assumes the indexed symmetry unless told otherwise. That is the safe choice: a range
complete in a group is also complete in any group containing it. The table shows how much
less rotation the higher symmetry would need, and `--assume` collects for it.

## Example: insulin

Cubic insulin (I2₁3, a = 78 Å), measured on an EIGER2 16M at Diamond Light Source
beamline I04, indexed by DIALS from two 1° wedges 90°
apart, at 2.0 Å, target 99%:

| Symmetry | Point group | Native: range for 99% | Anomalous: range for 99% |
| --- | --- | --- | --- |
| indexed as hR (R3) | 3 | 61.5° | 92.7° |
| metric-lowest (cubic) | 23 | 21.0° | 32.2° |
| metric-highest (cubic) | 432 | 13.7° | 17.2° |

Indexed in the cubic setting (I23), it finds the same: 21.1° native, 32.0° anomalous. The
two snapshots are in [tests/fixtures](tests/fixtures).

## How it is checked

- **Prediction against DIALS.** For the insulin snapshot, DIALS 3.21 predicts 1,017,951
  reflections to 1.2 Å in a full turn on its detector (which reaches 1.35 Å at its nearest
  edge). rapd3-strategy predicts the same number, at angles within 0.0001°.
- **Known ranges.** For crystals built from a cell with a symmetry axis along the spindle,
  the smallest range for a complete native data set matches Dauter (1999) *Acta Cryst.*
  D55, 1703–1717: 180° for P1 and for a two-fold along the spindle, 90° for 222 and 4,
  60° for 3 and 6, 45° for 422, 30° for 622.
- **Unique reflections against gemmi.** The number of unique reflections matches gemmi's
  for space groups from every crystal system.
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
