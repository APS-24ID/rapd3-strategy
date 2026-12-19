# Test fixtures

Every file here is derived from the first sweep, `ins10_1`, of a public dataset:

> Winter, G., Aragão, D. & Bertram, F. (2023). *Four sweep cubic insulin data set recorded using dose mode (1MGy / scan) on Diamond Light Source beamline i04*. Zenodo. https://doi.org/10.5281/zenodo.8376818

Cubic insulin, 3600 images of 0.1° on a DECTRIS EIGER2 16M at Diamond Light Source
beamline I04, recorded 2023-09-22 and shared under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images themselves are not
here; download them from the Zenodo record to rebuild these files.

| File | What it is | Made with |
| --- | --- | --- |
| `insulin_cI.expt` | DIALS's refined models from two 1° wedges of `ins10_1` (0–1° and 90–91°), in the cubic setting, with the image paths removed and the profile model (mosaicity) kept | DIALS 3.21: import, spot finding, indexing and refinement; the profile model from its integration |
| `insulin_hR.expt` | The same wedges in the rhombohedral setting DIALS recommended from so little data | as above, in the hR setting |
| `insulin_cI_dials_predictions.json` | DIALS's count of predicted reflections to 1.2 Å over a full turn, and 400 of them with their rotation angles, to check the predictions against | DIALS 3.21's `reflection_table.from_predictions` on `insulin_cI.expt` |
| `insulin_observed_2A.json` | What the full 360° sweep recorded: completeness of windows of rotation, and the range needed for 99% from each start, to 2 Å | `scripts/observed_completeness.py` on the sweep's unmerged, scaled reflections |
| `insulin_snapshot_dials.npz` | The two wedges' reflections as DIALS integrated them (summed, partiality ≥ 0.3): the columns stage 2 reads, in single precision | DIALS 3.21 `integrate` on the cubic models |
| `insulin_snapshot_mxi.npz` | The same wedges integrated by mxi | mxi 1.3.5 `refine` and `integrate` |
| `insulin_merged_truth.json` | The full sweep's merging statistics by resolution shell: multiplicity, ⟨I/σ⟩ and CC½ | mxi 1.3.5 `scale` on the whole sweep |

The dataset's four sweeps are four full turns of the same crystal at 1 MGy each, which
also makes it a reference for measuring radiation sensitivity (see `docs/plan.md`, M10).
