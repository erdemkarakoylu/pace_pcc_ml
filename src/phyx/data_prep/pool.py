"""Pass-1 pool: one day of paired Rrs/NOBM -> one parquet file (session 01).

Layout (resumable: a day is done when both its parquet and QA record exist):
    <out>/year=YYYY/month=MM/YYYY-MM-DD.parquet   pool rows for one day
    <out>/_qa/days/YYYY-MM-DD.json                QA summary + flags for one day
    <out>/_qa/boundaries/YYYYMM-YYYYMM.json       month-boundary check
    <out>/_qa/qa_summary.parquet, qa_flags.parquet, boundaries.parquet   (collected)
    <out>/_manifest.json                          (underscore: parquet readers skip it)

Rows: ocean cells (Rrs and NOBM agree) with every pool column finite, on the
spatial stride from sampling.yaml. Values are raw (no floor, no clipping).
Days with QA errors are not written; their QA record says why.
"""
import json
import os
import resource
import time
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd

from . import qa as Q
from . import readers as R

BYTES_PER_DAY = 135_053_568 + 8_100_000     # Rrs slab + NOBM day (QA note §1)


# --------------------------------------------------------------------------
# Day -> table
# --------------------------------------------------------------------------
def pool_columns(cfg: dict, bands: np.ndarray, prefix: str) -> list[str]:
    p = cfg["sampling"]["pool"]
    comps = cfg["nobm"]["components"]
    return (list(p["id_columns"]) + [f"{prefix}{w}" for w in bands]
            + list(p["nobm_columns"]) + [f"{p['target']}_{c}" for c in comps])


def day_to_frame(day: R.Day, cfg: dict, prefix: str) -> tuple[pd.DataFrame, dict]:
    """Flatten one Day to pool rows. Returns (frame, counts)."""
    p = cfg["sampling"]["pool"]
    stride = int(p.get("spatial_stride", 1))
    nl, nt = day.rrs.shape[:2]
    ii, jj = np.meshgrid(np.arange(nl), np.arange(nt), indexing="ij")

    ocean = np.isfinite(day.rrs).any(axis=-1)
    for arr in day.nobm.values():
        ocean &= np.isfinite(arr) if arr.ndim == 2 else np.isfinite(arr).any(axis=-1)
    on_stride = (ii % stride == 0) & (jj % stride == 0)

    target = day.nobm[p["target"]]                              # (lon, lat, 6)
    complete = (np.isfinite(day.rrs).all(axis=-1) & np.isfinite(target).all(axis=-1))
    for v in p["nobm_columns"]:
        complete &= np.isfinite(day.nobm[v])
    keep = ocean & on_stride & complete

    cols: dict[str, np.ndarray] = {
        "date": np.full(int(keep.sum()), day.date.to_datetime64().astype("datetime64[ms]")),
        "i": ii[keep].astype(np.int16),
        "j": jj[keep].astype(np.int16),
        "lat": np.broadcast_to(day.lat[None, :], (nl, nt))[keep].astype(np.float32),
        "lon": np.broadcast_to(day.lon[:, None], (nl, nt))[keep].astype(np.float32),
    }
    rrs = day.rrs[keep]                                          # (n, nb)
    for k, w in enumerate(day.wavelength):
        cols[f"{prefix}{int(w)}"] = rrs[:, k]
    for v in p["nobm_columns"]:
        cols[v] = day.nobm[v][keep]
    tg = target[keep]
    for k, c in enumerate(cfg["nobm"]["components"]):
        cols[f"{p['target']}_{c}"] = tg[:, k]

    counts = {
        "ocean_both": int(ocean.sum()),
        "on_stride": int((ocean & on_stride).sum()),
        "dropped_incomplete": int((ocean & on_stride & ~complete).sum()),
        "rows": int(keep.sum()),
    }
    return pd.DataFrame(cols), counts


# --------------------------------------------------------------------------
# Paths and atomic writes
# --------------------------------------------------------------------------
def day_path(out: Path, date: pd.Timestamp) -> Path:
    return out / f"year={date.year}" / f"month={date.month:02d}" / f"{date:%Y-%m-%d}.parquet"


def qa_day_path(out: Path, date: pd.Timestamp) -> Path:
    return out / "_qa" / "days" / f"{date:%Y-%m-%d}.json"


def qa_boundary_path(out: Path, ym_a: str, ym_b: str) -> Path:
    return out / "_qa" / "boundaries" / f"{ym_a}-{ym_b}.json"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Lossless float-friendly encoding: no dictionary pages, byte-stream-split
    float32 columns, zstd. On real 1998-01-01: 6.1 MB vs 10.7 MB with the
    defaults, 5x faster to write, identical on read-back (2026-12-08)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    floats = [c for c in df.columns if df[c].dtype == np.float32]
    df.to_parquet(tmp, index=False, compression="zstd",
                  use_dictionary=False, use_byte_stream_split=floats)
    os.replace(tmp, path)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(x).date())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def write_json(path: Path, obj) -> None:
    _atomic_write_bytes(path, json.dumps(_jsonable(obj), indent=1).encode())


def day_done(out: Path, date: pd.Timestamp) -> bool:
    """Done = QA record exists, and either the parquet exists or QA found errors."""
    q = qa_day_path(out, date)
    if not q.exists():
        return False
    rec = json.loads(q.read_text())
    if rec.get("written", False):
        return day_path(out, date).exists()
    return True          # QA errors: recorded, not retried unless asked


# --------------------------------------------------------------------------
# Worker side (one process per worker; each opens its own filesystem)
# --------------------------------------------------------------------------
_W: dict = {}


def init_worker(config_dir: str, bandset_name: str | None = None) -> None:
    cfg = R.load_configs(config_dir)
    name = bandset_name or cfg["sampling"]["pool"]["bandset"]
    bands, prefix = R.bandset(name)
    fs, _ = fsspec.core.url_to_fs(cfg["oasim"]["source"]["s3_prefix"])
    _W.update(cfg=cfg, bands=bands, prefix=prefix, fs=fs)


def process_day(yyyymm: str, day_index: int, out: str | None) -> dict:
    """Read, QA and (unless out is None or QA errors) write one day.
    out=None -> benchmark mode: read + QA only, nothing written."""
    cfg, fs = _W["cfg"], _W["fs"]
    t0 = time.time()
    day = R.read_day(fs, yyyymm, day_index, cfg, bands_nm=_W["bands"])
    t_read = time.time() - t0
    summary, flags = Q.check_day(day, cfg)
    rec = {"date": day.date, "yyyymm": yyyymm, "day_index": day_index,
           "summary": summary, "flags": flags, "read_s": t_read, "written": False}
    if out is not None and not Q.has_errors(flags):
        df, counts = day_to_frame(day, cfg, _W["prefix"])
        _atomic_write_parquet(df, day_path(Path(out), day.date))
        rec.update(counts=counts, written=True)
    rec["total_s"] = time.time() - t0
    rec["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    if out is not None:
        write_json(qa_day_path(Path(out), day.date), rec)
    return _jsonable(rec)


def process_boundary(ym_a: str, ym_b: str, out: str) -> dict:
    summary, flags = Q.check_month_boundary(_W["fs"], _W["cfg"], ym_a, ym_b)
    rec = {"summary": summary, "flags": flags}
    write_json(qa_boundary_path(Path(out), ym_a, ym_b), rec)
    return _jsonable(rec)


# --------------------------------------------------------------------------
# Collect QA records into tables
# --------------------------------------------------------------------------
def collect_qa(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    days, flags, bnd = [], [], []
    for f in sorted((out / "_qa" / "days").glob("*.json")):
        rec = json.loads(f.read_text())
        row = dict(rec["summary"])
        row.update({"written": rec.get("written"), "read_s": rec.get("read_s"),
                    "peak_rss_gb": rec.get("peak_rss_gb"), **(rec.get("counts") or {})})
        days.append(row)
        flags += rec["flags"]
    for f in sorted((out / "_qa" / "boundaries").glob("*.json")):
        rec = json.loads(f.read_text())
        bnd.append(rec["summary"])
        flags += rec["flags"]
    to_df = lambda rows: pd.DataFrame(rows) if rows else pd.DataFrame()
    return to_df(days), to_df(flags), to_df(bnd)