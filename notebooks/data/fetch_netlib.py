"""Fetch and decompress NETLIB LP instances on demand.

The NETLIB LP test set is distributed from ``netlib.org/lp/data`` in a compressed
``emps`` format rather than plain MPS. This utility downloads the canonical
decompressor (``emps.c``), compiles it once, downloads each requested instance,
and decompresses it to an MPS file under ``notebooks/data/netlib/``. Results are
cached, so re-running is cheap and offline after the first fetch.

The MPS files themselves are intentionally not committed; this script plus a
network connection reproduces them exactly from the authoritative source. It is
imported by the evaluation notebooks (cross-backend agreement and performance).

Usage:
    from fetch_netlib import netlib_mps, SMALL, LARGE
    path = netlib_mps("adlittle")          # -> Path to a decompressed .mps
    paths = {name: netlib_mps(name) for name in SMALL}
"""

from __future__ import annotations

import subprocess
import urllib.request
from pathlib import Path

_BASE = "https://www.netlib.org/lp/data"
_HERE = Path(__file__).resolve().parent
_CACHE = _HERE / "netlib"
_EMPS_SRC = _CACHE / "emps.c"
_EMPS_BIN = _CACHE / "emps"

# Instances that fit small-license commercial solvers (<= ~1000 columns), so the
# cross-backend dual-agreement study can compare HiGHS, Gurobi, CPLEX, and SCIP.
SMALL = [
    "afiro", "sc50a", "sc50b", "kb2", "adlittle", "blend", "share2b",
    "sc105", "stocfor1", "scagr7", "sc205", "share1b", "boeing2",
    "bore3d", "scsd1", "e226", "beaconfd",
]

# Larger instances for the performance scaling axis, solved with the open-source
# HiGHS backend (commercial small licenses will not load these).
LARGE = ["brandy", "bandm", "scagr25", "agg", "bnl1", "25fv47"]

ALL = SMALL + LARGE

#: Independently known optimal objective values, for sanity checks in notebooks.
KNOWN_OPTIMA = {
    "afiro": -464.7531, "adlittle": 225494.96, "sc50a": -64.5751, "sc50b": -70.0,
    "blend": -30.81215, "share2b": -415.7322, "sc105": -52.2021, "sc205": -52.2021,
    "stocfor1": -41131.98, "scagr7": -2331389.24, "share1b": -76589.32,
    "25fv47": 5501.846, "bandm": -158.6280, "scagr25": -14753433.06,
}


def _ensure_emps() -> Path:
    _CACHE.mkdir(parents=True, exist_ok=True)
    if _EMPS_BIN.exists():
        return _EMPS_BIN
    if not _EMPS_SRC.exists():
        urllib.request.urlretrieve(f"{_BASE}/emps.c", _EMPS_SRC)
    compiler = None
    for candidate in ("cc", "gcc", "clang"):
        if subprocess.run(["which", candidate], capture_output=True).returncode == 0:
            compiler = candidate
            break
    if compiler is None:
        raise RuntimeError("No C compiler (cc/gcc/clang) found to build the NETLIB emps decompressor.")
    subprocess.run([compiler, "-O2", "-o", str(_EMPS_BIN), str(_EMPS_SRC)], check=True,
                   capture_output=True)
    return _EMPS_BIN


def netlib_mps(name: str) -> Path:
    """Return a path to the decompressed MPS for a NETLIB instance, fetching it once."""
    name = name.lower()
    mps = _CACHE / f"{name}.mps"
    if mps.exists() and mps.stat().st_size > 0:
        return mps
    emps = _ensure_emps()
    compressed = _CACHE / f"{name}.emps"
    if not compressed.exists():
        urllib.request.urlretrieve(f"{_BASE}/{name}", compressed)
    with open(compressed, "rb") as src, open(mps, "wb") as dst:
        subprocess.run([str(emps)], stdin=src, stdout=dst, check=True)
    if mps.stat().st_size == 0:
        mps.unlink(missing_ok=True)
        raise RuntimeError(f"Decompression of NETLIB instance {name!r} produced an empty file.")
    return mps


if __name__ == "__main__":
    for n in ALL:
        try:
            p = netlib_mps(n)
            print(f"  {n:10s} -> {p.name} ({p.stat().st_size // 1024} KB)")
        except Exception as exc:  # pragma: no cover - diagnostic path
            print(f"  {n:10s} -> FAILED: {type(exc).__name__}: {exc}")
