"""RADDOSE-3D's own reference runs, reproduced through this package's wrapper.

RADDOSE-3D's examples publish inputs but no outputs. Its regression test,
test/se/raddo/raddose3D/GoldenRunTest.java in https://github.com/GarmanGroup/RADDOSE-3D,
runs the inputs below with seed 20260917 and compares every column of the summary with
test/resources/golden-mx-plain-summary.csv and golden-mx-escape-summary.csv: within 1e-5,
and 1e-3 for the columns that depend on a single voxel. The golden values are copied here
from those files. Skipped where RADDOSE-3D is not installed (set RADDOSE3D_JAR)."""

import pytest

from rapd3_strategy.raddose import Raddose3d, run_input

RD = Raddose3d()
pytestmark = pytest.mark.skipif(
    isinstance(RD.locate(), str), reason="RADDOSE-3D not available (set RADDOSE3D_JAR)"
)

SEED = 20260917
ESCAPE = "CALCULATEPEESCAPE TRUE\nCALCULATEFLESCAPE TRUE\nCALCSURROUNDING TRUE\n"
MX_WITH_ESCAPE = f"""Crystal
Type Cuboid
Dimensions 12 10 8
PixelsPerMicron 0.5
AbsCoefCalc RD3D
UnitCell 78.02 78.02 78.02
NumMonomers 24
NumResidues 51
ProteinHeavyAtoms Zn 0.333 S 6
SolventHeavyConc P 425
SolventFraction 0.641
{ESCAPE}
Beam
Type Gaussian
Flux 2e12
FWHM 20 20
Energy 12.1
Collimation Rectangular 30 30

Wedge 0 90
ExposureTime 10
AngularResolution 30
"""
MX_PLAIN = MX_WITH_ESCAPE.replace(ESCAPE, "")

HEADER = (
    "Wedge Number, Average DWD, Last DWD,Elastic Yield (wedge), Diffraction Efficiency, "
    "AD-WC, AD-ExpRegion, Max Dose, Dose Threshold, Abs En Threshold, TAD, Dose Contrast, "
    "Used Volume, Wedge Absorbed Energy, Dose Inefficiency, Dose Inefficiency PE"
)
GOLDEN = {
    "plain": "1, 12.614139, 25.124570, 8.877302e+08, 7.037581e+07, 25.303205, 25.303205, "
    "28.300745, 22.209540, 95.000000, 25.755048, 1.098843, 100.000000, 2.711932e-05, "
    "1043564052.627584, 1065996285.393230",
    "escape": "1, 12.625898, 25.176337, 8.877302e+08, 7.031027e+07, 25.380823, 25.380823, "
    "30.114704, 22.017719, 95.000000, 25.834052, 1.165698, 100.000000, 2.711932e-05, "
    "1110452103.999280, 1130853240.471721",
}
SINGLE_VOXEL = {"Max Dose", "Dose Threshold", "Dose Contrast", "Dose Inefficiency",
                "Dose Inefficiency PE"}  # fmt: skip


@pytest.mark.parametrize("name, text", [("plain", MX_PLAIN), ("escape", MX_WITH_ESCAPE)])
def test_golden_run_reproduced(name, text):
    row, _ = run_input(RD, text, seed=SEED)
    names = [h.strip() for h in HEADER.split(",")]
    expected = dict(zip(names, (v.strip() for v in GOLDEN[name].split(",")), strict=True))
    assert set(row) == set(expected)
    for col, want in expected.items():
        rel = 1e-3 if col in SINGLE_VOXEL else 1e-5
        assert float(row[col]) == pytest.approx(float(want), rel=rel, abs=1e-12), col
