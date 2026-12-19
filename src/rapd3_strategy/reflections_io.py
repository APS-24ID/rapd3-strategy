"""Reading integrated reflections: DIALS ``.refl`` (msgpack) and mxi ``.rflx`` (HDF5).

Both hold DIALS's reflection table with the same column names. The ``.refl`` reader decodes
the part of msgpack that DIALS writes, so it needs no msgpack package; ``.rflx`` needs
h5py.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# DIALS column types: numpy dtype and the number of values per row.
_TYPES = {
    "int": ("<i4", 1),
    "std::size_t": ("<u8", 1),
    "double": ("<f8", 1),
    "bool": ("|b1", 1),
    "vec2<double>": ("<f8", 2),
    "vec3<double>": ("<f8", 3),
    "mat3<double>": ("<f8", 9),
    "int6": ("<i4", 6),
    "miller_index": ("<i4", 3),
    "cctbx::miller::index<>": ("<i4", 3),
}

# The columns read; any others are skipped.
COLUMNS = (
    "id",
    "miller_index",
    "d",
    "intensity.sum.value",
    "intensity.sum.variance",
    "intensity.prf.value",
    "intensity.prf.variance",
    "background.mean",
    "num_pixels.foreground",
    "num_pixels.background",
    "num_pixels.background_used",
    "partiality",
    "lp",
    "qe",
    "zeta",
    "bbox",
    "flags",
    "xyzcal.px",
    "s1",
)


class _Unpacker:
    """Enough of msgpack for DIALS's reflection tables."""

    def __init__(self, data: bytes):
        self.data = memoryview(data)
        self.pos = 0

    def _take(self, n: int) -> memoryview:
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def _uint(self, n: int) -> int:
        return int.from_bytes(self._take(n), "big")

    def value(self):  # noqa: C901 - one branch per msgpack type
        b = self._take(1)[0]
        if b <= 0x7F:
            return b
        if 0x80 <= b <= 0x8F:
            return self._map(b & 0x0F)
        if 0x90 <= b <= 0x9F:
            return [self.value() for _ in range(b & 0x0F)]
        if 0xA0 <= b <= 0xBF:
            return bytes(self._take(b & 0x1F)).decode()
        if b >= 0xE0:
            return b - 0x100
        if b == 0xC0:
            return None
        if b in (0xC2, 0xC3):
            return b == 0xC3
        if b in (0xC4, 0xC5, 0xC6):
            return self._take(self._uint({0xC4: 1, 0xC5: 2, 0xC6: 4}[b]))
        if b in (0xCA, 0xCB):
            n = 4 if b == 0xCA else 8
            return struct.unpack(">f" if n == 4 else ">d", self._take(n))[0]
        if b in (0xCC, 0xCD, 0xCE, 0xCF):
            return self._uint({0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}[b])
        if b in (0xD0, 0xD1, 0xD2, 0xD3):
            n = {0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8}[b]
            return int.from_bytes(self._take(n), "big", signed=True)
        if b in (0xD9, 0xDA, 0xDB):
            return bytes(self._take(self._uint({0xD9: 1, 0xDA: 2, 0xDB: 4}[b]))).decode()
        if b in (0xDC, 0xDD):
            return [self.value() for _ in range(self._uint(2 if b == 0xDC else 4))]
        if b in (0xDE, 0xDF):
            return self._map(self._uint(2 if b == 0xDE else 4))
        raise ValueError(f"msgpack type 0x{b:02x} is not one DIALS writes")

    def _map(self, n: int) -> dict:
        out = {}
        for _ in range(n):
            k = self.value()
            out[k] = self.value()
        return out


@dataclass
class Reflections:
    """Integrated reflections: columns by DIALS name, all of the same length."""

    columns: dict[str, np.ndarray]
    identifiers: dict[int, str]
    source: str  # "dials" or "mxi"

    def __len__(self) -> int:
        return len(next(iter(self.columns.values())))

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    def __contains__(self, name: str) -> bool:
        return name in self.columns

    def select(self, keep: np.ndarray) -> Reflections:
        return Reflections(
            {k: v[keep] for k, v in self.columns.items()}, self.identifiers, self.source
        )


def _read_refl(path: Path) -> Reflections:
    doc = _Unpacker(path.read_bytes()).value()
    if not (isinstance(doc, list) and doc and doc[0] == "dials::af::reflection_table"):
        raise ValueError(f"{path} is not a DIALS reflection table")
    table = doc[2]
    nrows = table["nrows"]
    cols = {}
    for name, (typename, (n, blob)) in table["data"].items():
        if name not in COLUMNS or typename not in _TYPES:
            continue
        dtype, width = _TYPES[typename]
        a = np.frombuffer(bytes(blob), dtype=dtype)
        if len(a) != n * width or n != nrows:
            raise ValueError(f"{path}: column {name} has {len(a)} values for {nrows} rows")
        cols[name] = a.reshape(nrows, width) if width > 1 else a
    return Reflections(cols, {int(k): v for k, v in table.get("identifiers", {}).items()}, "dials")


def _read_rflx(path: Path) -> Reflections:
    try:
        import h5py
        import hdf5plugin  # noqa: F401 - registers the bitshuffle-LZ4 filter mxi uses
    except ImportError as e:
        raise ValueError(
            f"reading {path.name} needs h5py and hdf5plugin: pip install 'rapd3-strategy[rflx]'"
        ) from e

    with h5py.File(path, "r") as f:
        groups = sorted(f["reflections"], key=int)
        parts = []
        for g in groups:
            grp = f["reflections"][g]
            parts.append({c: grp[c][()] for c in COLUMNS if c in grp})
    names = set.intersection(*(set(p) for p in parts))
    cols = {c: np.concatenate([p[c] for p in parts]) for c in names}
    return Reflections(cols, {}, "mxi")


def read_reflections(path: str | Path) -> Reflections:
    """Read a DIALS ``.refl`` or mxi ``.rflx``, by its content."""
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(8)
    if magic.startswith(b"\x89HDF"):
        return _read_rflx(path)
    return _read_refl(path)


# DIALS's reflection flags.
INTEGRATED_SUM = 1 << 8
INTEGRATED_PRF = 1 << 9
BAD = (1 << 13) | (1 << 14) | (1 << 15) | (1 << 16)  # foreground/background invalid, overloaded
