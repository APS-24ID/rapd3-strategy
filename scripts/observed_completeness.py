"""Observed completeness of a full rotation run, for windows of start and range.

Reads an unmerged MTZ (with ROT, the rotation angle of each observation, and M/ISYM) and
writes, for each window, the fraction of unique reflections to ``--d-min`` observed at
least once with ROT inside it: native (Friedel mates merged) and anomalous (I+ and I-
apart). This is the truth that the geometry stage's predictions are tested against.

    uv run python scripts/observed_completeness.py unmerged.mtz --d-min 2.0 -o truth.json
"""

import argparse
import json

import gemmi
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mtz")
    p.add_argument("--d-min", type=float, required=True)
    p.add_argument("--starts", default="0:360:30")
    p.add_argument("--ranges", default="5,10,15,20,30,45,60,90")
    p.add_argument("--target", type=float, default=0.99)
    p.add_argument("-o", "--output", required=True)
    a = p.parse_args()
    mtz = gemmi.read_mtz_file(a.mtz)
    data = np.array(mtz, copy=False)
    col = {c.label: i for i, c in enumerate(mtz.columns)}
    hkl = data[:, [col["H"], col["K"], col["L"]]].astype(int)
    d = mtz.cell.calculate_d_array(hkl)
    keep = d >= a.d_min
    hkl, rot = hkl[keep], data[keep, col["ROT"]] % 360.0
    plus = data[keep, col["M/ISYM"]].astype(int) % 256 % 2  # odd ISYM: I+
    # A centric reflection's I+ and I- are the same: count it once.
    plus[mtz.spacegroup.operations().centric_flag_array(hkl)] = 0
    every = gemmi.make_miller_array(mtz.cell, mtz.spacegroup, a.d_min, unique=True)
    n_native = len(every)
    centric = mtz.spacegroup.operations().centric_flag_array(every)
    n_anomalous = 2 * n_native - int(centric.sum())
    span = 1000
    key = (hkl[:, 0] + 500) * span * span + (hkl[:, 1] + 500) * span + hkl[:, 2] + 500
    akey = key * 2 + plus
    c0, c1, c2 = (int(x) for x in a.starts.split(":"))
    out = {
        "space_group": mtz.spacegroup.hm,
        "d_min": a.d_min,
        "n_native": n_native,
        "n_anomalous": n_anomalous,
        "windows": [],
    }
    for s in range(c0, c1, c2):
        delta = (rot - s) % 360.0
        for w in (float(x) for x in a.ranges.split(",")):
            inside = delta < w
            native = len(np.unique(key[inside])) / n_native
            anomalous = len(np.unique(akey[inside])) / n_anomalous
            row = {"start": s, "range": w, "native": round(native, 5)}
            row["anomalous"] = round(anomalous, 5)
            out["windows"].append(row)
    # The smallest range reaching the target from each start (every 10 degrees): for each
    # unique reflection, the rotation until it is first observed; then the target quantile.
    out["target"] = a.target
    out["min_range"] = []
    for s in range(0, 360, 10):
        delta = (rot - s) % 360.0
        row = {"start": s}
        for name, k, n in (("native", key, n_native), ("anomalous", akey, n_anomalous)):
            order = np.lexsort((delta, k))
            ks, ds = k[order], delta[order]
            first = np.r_[True, ks[1:] != ks[:-1]]
            need = np.sort(ds[first])
            m = int(np.ceil(a.target * n))
            row[name] = round(float(need[m - 1]), 2) if m <= len(need) else None
        out["min_range"].append(row)
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
