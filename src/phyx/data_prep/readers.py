"""Readers for the OASIM Rrs / NOBM 1998–2021 monthly files (session 01).

Facts this module relies on (claude/qa_nobm_oasim.md, docs/qa_nobm_oasim.md):
- One file per month per set; one global field per day; real calendar.
- Storage is uncompressed and contiguous, so a whole day is one contiguous
  slab. Read the whole day, then select bands in memory: lazy per-band reads
  over S3 are strided and very slow.
- Array order is (date, lon, lat[, wavelength|component]).
  i = lon index, j = lat index, everywhere.
- NOBM lon/lat are indices; the coordinates come from the Rrs file
  (identical masks, same latitude order).

Leakage rule 1: files in the held-out test years can only be opened with
allow_test=True (sessions 03 and 05 only).

Warnings about provisional/unknown units are issued once, by the caller, via
`assumptions_in_force()`; the per-day readers stay silent.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import xarray as xr
import yaml

log = logging.getLogger(__name__)

# src/phyx/data_prep/readers.py -> repo root is parents[3] (editable install)
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config" / "data"
BANDSETS_PATH = REPO_ROOT / "src" / "phyx" / "config" / "bandsets.yaml"

RRS_DIMS = ("date", "lon", "lat", "wavelength")
NOBM_DIMS_2D = ("date", "lon", "lat")
NOBM_DIMS_3D = ("date", "lon", "lat", "component")


class TestYearAccessError(RuntimeError):
    """Raised when a held-out test-year file is opened without allow_test=True."""


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def load_configs(config_dir: Path | str = CONFIG_DIR) -> dict:
    """Load config/data/{oasim,nobm,sampling}.yaml into one dict."""
    config_dir = Path(config_dir)
    out = {}
    for name in ("oasim", "nobm", "sampling"):
        with open(config_dir / f"{name}.yaml") as f:
            out[name] = yaml.safe_load(f)
    return out


def bandset(name: str, path: Path | str = BANDSETS_PATH) -> tuple[np.ndarray, str]:
    """Return (wavelengths in nm, column prefix) for a whitelist band set."""
    with open(path) as f:
        spec = yaml.safe_load(f)[name]
    if spec["kind"] != "whitelist":
        raise ValueError(f"Unsupported band-set kind: {spec['kind']!r}")
    wl = np.arange(spec["start_nm"], spec["stop_nm"] + 1, spec["step_nm"], dtype=int)
    return wl, spec["prefix"]


def assumptions_in_force(nobm_cfg: dict, var_names: Sequence[str]) -> list[str]:
    """Warn once for every variable (or component) read whose status isn't
    'confirmed', and return the sorted assumption IDs the run depends on
    (for the run manifest)."""
    ids: set[str] = set()
    for v in var_names:
        spec = nobm_cfg["variables"][v]
        ids.update(spec.get("assumption") or [])
        entries = spec.get("components") or {"": spec}
        for comp, s in entries.items():
            ids.update(s.get("assumption") or [])
            status = s.get("status", "unknown")
            if status != "confirmed":
                label = f"{v}[{comp}]" if comp else v
                log.warning(
                    "NOBM %s: units %r are %s (%s; assumptions %s)",
                    label, s.get("units"), status, s.get("source"),
                    ", ".join(s.get("assumption") or []) or "none",
                )
    return sorted(ids, key=lambda a: int(a[1:]))


# --------------------------------------------------------------------------
# Paths, test-year guard, opening
# --------------------------------------------------------------------------
def check_year_allowed(year: int, cfg: dict, allow_test: bool = False) -> None:
    split = cfg["sampling"]["split"]
    lo, hi = split["test_years"]
    if split.get("guard_test_years", True) and lo <= year <= hi and not allow_test:
        raise TestYearAccessError(
            f"{year} is a held-out test year ({lo}–{hi}); "
            "pass allow_test=True only in extraction (03) or evaluation (05)."
        )


def month_path(kind: str, yyyymm: str, cfg: dict) -> str:
    """S3 path (without the s3:// scheme handled by s3fs) for 'oasim' or 'nobm'."""
    src = cfg[kind]["source"]
    return src["s3_prefix"].rstrip("/") + "/" + src["file_pattern"].format(yyyymm=yyyymm)


@contextmanager
def open_month(fs, kind: str, yyyymm: str, cfg: dict, allow_test: bool = False) -> Iterator[xr.Dataset]:
    """Open one monthly file lazily over an fsspec filesystem (s3fs on EC2)."""
    check_year_allowed(int(yyyymm[:4]), cfg, allow_test)
    r = cfg[kind]["read"]
    path = month_path(kind, yyyymm, cfg)
    with fs.open(path, mode="rb", block_size=r["block_size"], cache_type=r["cache_type"]) as f:
        with xr.open_dataset(f, engine=r["engine"], cache=False) as ds:
            yield ds


# --------------------------------------------------------------------------
# One day
# --------------------------------------------------------------------------
@dataclass
class Day:
    """One day of paired Rrs + NOBM fields on the shared (lon, lat) grid."""
    date: pd.Timestamp
    yyyymm: str
    day_index: int                      # 0-based position in the monthly file
    lon: np.ndarray                     # (288,) degrees, 0–360 (from the Rrs file)
    lat: np.ndarray                     # (234,) degrees, south → north
    wavelength: np.ndarray              # (nb,) nm, selected bands
    rrs: np.ndarray                     # (288, 234, nb) float32, sr-1
    nobm: dict[str, np.ndarray]         # (288, 234) or (288, 234, 6) float32
    meta: dict = field(default_factory=dict)   # file-level facts for QA


def _check_dims(da: xr.DataArray, expected: tuple[str, ...], label: str) -> None:
    if tuple(da.dims) != expected:
        raise ValueError(f"{label}: dims {da.dims} != expected {expected}")


def read_day(
    fs,
    yyyymm: str,
    day_index: int,
    cfg: dict,
    bands_nm: Sequence[int] | None = None,
    nobm_vars: Sequence[str] | None = None,
    allow_test: bool = False,
) -> Day:
    """Read one whole day from both sets and return it on the Rrs grid.

    bands_nm   wavelengths to keep (None = all 501). Must exist exactly in the file.
    nobm_vars  NOBM variables to read (None = all in nobm.yaml).
    """
    year, month = int(yyyymm[:4]), int(yyyymm[4:])
    date = pd.Timestamp(year=year, month=month, day=day_index + 1)

    # --- Rrs: read the whole day slab, then select bands in memory ---------
    with open_month(fs, "oasim", yyyymm, cfg, allow_test) as ds:
        var = cfg["oasim"]["variable"]["name"]
        _check_dims(ds[var], RRS_DIMS, f"rrs {yyyymm}")
        wl_all = ds["wavelength"].values.astype(int)
        slab = ds[var].isel(date=day_index).values          # (lon, lat, 501), ≈135 MB
        # QA on the full spectrum before the unused bands are dropped (no extra reads)
        full_stats = rrs_full_spectrum_stats(slab, wl_all, cfg["oasim"]["qa"])
        if bands_nm is None:
            rrs, wl = slab, wl_all
        else:
            bands_nm = np.asarray(bands_nm, dtype=int)
            idx = np.searchsorted(wl_all, bands_nm)
            if idx.max(initial=0) >= wl_all.size or not np.array_equal(wl_all[idx], bands_nm):
                raise ValueError(f"Requested bands not all present in {yyyymm} Rrs file")
            rrs, wl = np.ascontiguousarray(slab[..., idx]), bands_nm
            del slab
        meta = {
            "rrs_n_days": int(ds.sizes["date"]),
            "rrs_shape": {d: int(ds.sizes[d]) for d in ("lon", "lat", "wavelength")},
            "rrs_wavelength_range": (int(wl_all[0]), int(wl_all[-1])),
            "rrs_full": full_stats,
        }
        lon = ds["lon"].values.astype(np.float32)
        lat = ds["lat"].values.astype(np.float32)

    # --- NOBM: small (≈8 MB/day), read every requested variable -----------
    nobm, nobm_meta = read_nobm_day(fs, yyyymm, day_index, cfg, nobm_vars, allow_test)
    meta.update(nobm_meta)

    return Day(date, yyyymm, day_index, lon, lat, wl, rrs.astype(np.float32, copy=False), nobm, meta)


def read_nobm_day(
    fs,
    yyyymm: str,
    day_index: int,
    cfg: dict,
    nobm_vars: Sequence[str] | None = None,
    allow_test: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    """Read one day of NOBM only (≈8 MB). Used by read_day and by the
    month-boundary continuity check. Returns (arrays, file-level meta)."""
    names = list(nobm_vars) if nobm_vars is not None else list(cfg["nobm"]["variables"])
    nobm: dict[str, np.ndarray] = {}
    with open_month(fs, "nobm", yyyymm, cfg, allow_test) as ds:
        for v in names:
            expected = NOBM_DIMS_3D if ds[v].ndim == 4 else NOBM_DIMS_2D
            _check_dims(ds[v], expected, f"nobm {v} {yyyymm}")
            nobm[v] = ds[v].isel(date=day_index).values.astype(np.float32, copy=False)
        meta = {
            "nobm_n_days": int(ds.sizes["date"]),
            "nobm_shape": {d: int(ds.sizes[d]) for d in ("lon", "lat")},
        }
        if "component" in ds.coords or "component" in ds.variables:
            meta["nobm_components"] = [
                c.decode() if isinstance(c, bytes) else str(c) for c in ds["component"].values
            ]
    return nobm, meta


def rrs_full_spectrum_stats(slab: np.ndarray, wl_all: np.ndarray, qa_cfg: dict) -> dict:
    """Summary of one day's full 250–750 nm Rrs over ocean pixels, computed
    before band selection so QA covers the bands the pool drops.

    ocean pixel = finite at one wavelength at least."""
    finite = np.isfinite(slab)                              # (lon, lat, 501) bool, ≈34 MB
    ocean = finite.any(axis=-1)
    vals = slab[ocean]                                       # (n_ocean, 501)
    fin = finite[ocean]
    v = vals[fin]
    lo, hi = qa_cfg["red_tail_nm"]
    tail = (wl_all >= lo) & (wl_all <= hi)
    tail_vals = vals[:, tail]
    return {
        "ocean_pixels": int(ocean.sum()),
        "partial_nan_pixels": int((~fin.all(axis=1)).sum()),   # ocean pixels with any NaN band
        "min": float(v.min()) if v.size else float("nan"),
        "max": float(v.max()) if v.size else float("nan"),
        "n_below_min": int((v < qa_cfg["rrs_min"]).sum()),
        "n_above_max": int((v > qa_cfg["rrs_max"]).sum()),
        "n_near_fill": int((np.abs(v) > 1e30).sum()),
        "red_tail_median": float(np.nanmedian(tail_vals)) if tail_vals.size else float("nan"),
    }


# --------------------------------------------------------------------------
# Which days go in the pool
# --------------------------------------------------------------------------
def pool_days(sampling_cfg: dict) -> pd.DataFrame:
    """Days of the pass-1 pool: every `day_stride`-th day from start to end,
    counted continuously across years. Columns: date, yyyymm, day_index."""
    p = sampling_cfg["pool"]
    dates = pd.date_range(p["start"], p["end"], freq="D")[:: p["day_stride"]]
    return pd.DataFrame({
        "date": dates,
        "yyyymm": dates.strftime("%Y%m"),
        "day_index": dates.day - 1,
    })