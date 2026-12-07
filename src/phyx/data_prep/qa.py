"""Automatic QA for the OASIM Rrs / NOBM ingestion (session 01).

Implements the checks in claude/qa_nobm_oasim.md §8 (docs/qa_nobm_oasim.md):
  1. month pairing / day counts          -> check_day: "day_count"
  2. shape, coordinates, components      -> check_day: "structure"
  3. land/ocean mask agreement, NaNs in the ocean, mask stability
                                          -> check_day: "mask", summary "mask_hash"
  4. value ranges, values near 1e38      -> check_day: "range", "near_fill"
  5. tot = sum(phy)                      -> check_day: "tot_sum"
  6. tpp = sum(pp)                       -> check_day: "tpp_sum"
  7. continuity at month boundaries      -> check_month_boundary (NOBM only; extra reads)
  8. Rrs sanity on the full 250–750 nm spectrum (range, red tail)
                                          -> check_day: "rrs_full"

Every check returns plain dicts so results can be written as tables:
  summary  one row per day (or per boundary) of measured values
  flags    one row per problem: date, check, var, severity, value, detail
Severity: "error" = structure broken (the caller should stop or skip the day);
          "warn"  = suspicious values (logged, data kept raw).
"""
from __future__ import annotations

import calendar
import hashlib

import numpy as np
import pandas as pd

from .readers import Day, read_nobm_day

NEAR_FILL = 1e30
RANGE_RTOL = 1e-6          # tolerance on value-range limits (float32 rounding)


def _flag(flags, date, check, var, severity, value, detail):
    flags.append({
        "date": pd.Timestamp(date), "check": check, "var": var,
        "severity": severity, "value": value, "detail": detail,
    })


def has_errors(flags: list[dict]) -> bool:
    return any(f["severity"] == "error" for f in flags)


def mask_hash(ocean: np.ndarray) -> str:
    """Short fingerprint of an ocean mask, for day-to-day stability checks."""
    return hashlib.sha1(np.packbits(ocean).tobytes()).hexdigest()[:12]


# --------------------------------------------------------------------------
# One day
# --------------------------------------------------------------------------
def check_day(day: Day, cfg: dict) -> tuple[dict, list[dict]]:
    """Run checks 1–6 and 8 on one Day. Returns (summary, flags)."""
    flags: list[dict] = []
    d, m = day.date, day.meta
    ocfg, ncfg = cfg["oasim"], cfg["nobm"]

    # 1. Day counts: both files hold every calendar day of the month
    year, month = int(day.yyyymm[:4]), int(day.yyyymm[4:])
    n_cal = calendar.monthrange(year, month)[1]
    for k in ("rrs_n_days", "nobm_n_days"):
        if m.get(k) != n_cal:
            _flag(flags, d, "day_count", k, "error", m.get(k), f"expected {n_cal} days in {day.yyyymm}")

    # 2. Structure: shape, wavelength range, coordinates, component order
    g = ocfg["grid"]
    if m.get("rrs_shape") != dict(g["shape"]):
        _flag(flags, d, "structure", "rrs", "error", str(m.get("rrs_shape")), f"expected {g['shape']}")
    if tuple(m.get("rrs_wavelength_range", ())) != (g["wavelength"]["first"], g["wavelength"]["last"]):
        _flag(flags, d, "structure", "wavelength", "error", str(m.get("rrs_wavelength_range")), "range")
    exp_ll = {"lon": g["shape"]["lon"], "lat": g["shape"]["lat"]}
    if m.get("nobm_shape") != exp_ll:
        _flag(flags, d, "structure", "nobm", "error", str(m.get("nobm_shape")), f"expected {exp_ll}")
    lon_ok = (day.lon.size == g["shape"]["lon"]
              and np.isclose(day.lon[0], g["lon"]["first"]) and np.isclose(day.lon[-1], g["lon"]["last"])
              and np.allclose(np.diff(day.lon), g["lon"]["step"], atol=1e-4))
    lat_ok = (day.lat.size == g["lat"]["n"]
              and np.isclose(day.lat[0], g["lat"]["first"], atol=1e-3)
              and np.isclose(day.lat[-1], g["lat"]["last"], atol=1e-2)
              and np.all(np.diff(day.lat) > 0))
    if not lon_ok:
        _flag(flags, d, "structure", "lon", "error", f"{day.lon[0]}..{day.lon[-1]}", "lon coordinates differ from config")
    if not lat_ok:
        _flag(flags, d, "structure", "lat", "error", f"{day.lat[0]}..{day.lat[-1]}", "lat coordinates differ from config")
    comps = m.get("nobm_components")
    if comps is not None and comps != list(ncfg["components"]):
        _flag(flags, d, "structure", "component", "error", str(comps), f"expected {ncfg['components']}")

    # 3. Masks: Rrs ocean vs NOBM ocean (from t), NaNs inside / values outside
    # NOBM ocean = cells where any NOBM variable has a value, so one variable's
    # missing cell is reported once (as that variable's NaN), not as a mask change.
    ocean = np.isfinite(day.rrs).any(axis=-1)
    ocean_nobm = np.zeros_like(ocean)
    for arr in day.nobm.values():
        ocean_nobm |= np.isfinite(arr) if arr.ndim == 2 else np.isfinite(arr).any(axis=-1)
    mismatch = int((ocean != ocean_nobm).sum())
    if mismatch:
        _flag(flags, d, "mask", "rrs vs nobm", "error", mismatch, "cells where Rrs and NOBM masks disagree")
    expected_cells = g.get("ocean_cells_expected")
    if expected_cells is not None and int(ocean.sum()) != expected_cells:
        _flag(flags, d, "mask", "ocean_cells", "warn", int(ocean.sum()), f"expected {expected_cells}")
    # Each NOBM variable is compared with NOBM's own mask, so a single Rrs/NOBM
    # disagreement is reported once (above), not once per variable.
    nan_in_ocean_total = 0
    for v, arr in day.nobm.items():
        fin_all = np.isfinite(arr) if arr.ndim == 2 else np.isfinite(arr).all(axis=-1)
        fin_any = np.isfinite(arr) if arr.ndim == 2 else np.isfinite(arr).any(axis=-1)
        n_nan = int((ocean_nobm & ~fin_all).sum())
        n_land = int((~ocean_nobm & fin_any).sum())
        nan_in_ocean_total += n_nan
        if n_nan:
            _flag(flags, d, "mask", v, "warn", n_nan, "NaN inside the ocean mask")
        if n_land:
            _flag(flags, d, "mask", v, "warn", n_land, "finite values outside the ocean mask")

    # 4. Value ranges and near-fill values (cells that are ocean in both sets)
    both = ocean & ocean_nobm
    for v, arr in day.nobm.items():
        spec = ncfg["variables"].get(v, {})
        qa = spec.get("qa") or {}
        vals = arr[both]
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            continue
        n_fill = int((np.abs(vals) > NEAR_FILL).sum())
        if n_fill:
            _flag(flags, d, "near_fill", v, "error", n_fill, f"|x| > {NEAR_FILL:g}")
        lo, hi = qa.get("min"), qa.get("max")
        # relative tolerance: model caps stored in float32 land a hair past the
        # bound (e.g. h = 200.00002, A4); 0 stays exactly 0
        n_lo = int((vals < lo - RANGE_RTOL * abs(lo)).sum()) if lo is not None else 0
        n_hi = int((vals > hi + RANGE_RTOL * abs(hi)).sum()) if hi is not None else 0
        if n_lo:
            _flag(flags, d, "range", v, "warn", n_lo, f"below {lo} (min {vals.min():.4g})")
        if n_hi:
            _flag(flags, d, "range", v, "warn", n_hi, f"above {hi} (max {vals.max():.4g})")

    # 5./6. Consistency: tot = sum(phy), tpp = sum(pp)
    cc = ncfg.get("consistency_checks", {})
    sums = {}
    for total, parts, key in (("tot", "phy", "tot_equals_sum_phy"), ("tpp", "pp", "tpp_equals_sum_pp")):
        if total not in day.nobm or parts not in day.nobm or key not in cc:
            continue
        t = day.nobm[total][both].astype(np.float64)
        s = day.nobm[parts][both].astype(np.float64).sum(axis=-1)
        diff = np.abs(t - s)
        rtol = cc[key]["rtol"]
        # relative to the total, with a tiny absolute floor for near-zero totals
        bad = diff > rtol * np.abs(t) + 1e-12
        rel = diff / np.maximum(np.abs(t), 1e-12)
        sums[f"{total}_max_abs_diff"] = float(np.nanmax(diff)) if diff.size else float("nan")
        sums[f"{total}_max_rel_diff"] = float(np.nanmax(rel)) if rel.size else float("nan")
        if int(bad.sum()):
            _flag(flags, d, f"{total}_sum", total, "warn", int(bad.sum()),
                  f"{total} != sum({parts}) beyond rtol {rtol}; max rel diff {np.nanmax(rel):.3g}")

    # 8. Rrs over the full spectrum (computed by the reader before band selection)
    rf = m.get("rrs_full") or {}
    q = ocfg["qa"]
    if rf:
        if rf["n_near_fill"]:
            _flag(flags, d, "near_fill", "rrs", "error", rf["n_near_fill"], f"|x| > {NEAR_FILL:g}")
        if rf["n_below_min"]:
            _flag(flags, d, "rrs_full", "rrs", "warn", rf["n_below_min"], f"below {q['rrs_min']} (min {rf['min']:.3g})")
        if rf["n_above_max"]:
            _flag(flags, d, "rrs_full", "rrs", "warn", rf["n_above_max"], f"above {q['rrs_max']} (max {rf['max']:.3g})")
        if rf["red_tail_median"] > q["red_tail_max_median"]:
            _flag(flags, d, "rrs_full", "rrs_red_tail", "warn", rf["red_tail_median"],
                  f"median {q['red_tail_nm']} nm above {q['red_tail_max_median']}")
        if rf["partial_nan_pixels"]:
            _flag(flags, d, "rrs_full", "rrs", "warn", rf["partial_nan_pixels"], "ocean pixels with some NaN bands")
        if rf["ocean_pixels"] != int(ocean.sum()):
            _flag(flags, d, "mask", "rrs_bands", "warn", rf["ocean_pixels"],
                  f"full-spectrum ocean pixels differ from selected-band ocean ({int(ocean.sum())})")

    summary = {
        "date": d, "yyyymm": day.yyyymm, "day_index": day.day_index,
        "ocean_cells": int(ocean.sum()), "mask_hash": mask_hash(ocean),
        "mask_mismatch": mismatch, "nobm_nan_in_ocean": nan_in_ocean_total,
        **sums,
        **{f"rrs_full_{k}": v for k, v in rf.items()},
        "n_warn": sum(f["severity"] == "warn" for f in flags),
        "n_error": sum(f["severity"] == "error" for f in flags),
    }
    return summary, flags


# --------------------------------------------------------------------------
# 7. Month boundaries (NOBM only: 3 extra days ≈ 24 MB per boundary)
# --------------------------------------------------------------------------
def month_boundaries(start: str, end: str) -> list[tuple[str, str]]:
    """Consecutive (yyyymm, next yyyymm) pairs with both months in [start, end]."""
    months = pd.period_range(pd.Period(start, "M"), pd.Period(end, "M"), freq="M")
    ym = [p.strftime("%Y%m") for p in months]
    return list(zip(ym[:-1], ym[1:]))


def check_month_boundary(fs, cfg: dict, ym_a: str, ym_b: str,
                         variables: tuple[str, ...] = ("t", "tot"),
                         allow_test: bool = False) -> tuple[dict, list[dict]]:
    """Compare the step across a file boundary (last day of ym_a -> first day of
    ym_b) with the step between the last two days of ym_a. Median absolute
    change over ocean cells; flag if the boundary step exceeds
    `month_boundary_step_factor` times the within-month step."""
    factor = cfg["nobm"]["consistency_checks"]["month_boundary_step_factor"]
    y, mo = int(ym_a[:4]), int(ym_a[4:])
    n_a = calendar.monthrange(y, mo)[1]
    a2, _ = read_nobm_day(fs, ym_a, n_a - 2, cfg, variables, allow_test)
    a1, _ = read_nobm_day(fs, ym_a, n_a - 1, cfg, variables, allow_test)
    b0, _ = read_nobm_day(fs, ym_b, 0, cfg, variables, allow_test)
    date_b = pd.Timestamp(year=int(ym_b[:4]), month=int(ym_b[4:]), day=1)
    flags: list[dict] = []
    summary = {"boundary": f"{ym_a}->{ym_b}", "date": date_b}
    for v in variables:
        ok = np.isfinite(a2[v]) & np.isfinite(a1[v]) & np.isfinite(b0[v])
        within = float(np.median(np.abs(a1[v][ok] - a2[v][ok]))) if ok.any() else float("nan")
        across = float(np.median(np.abs(b0[v][ok] - a1[v][ok]))) if ok.any() else float("nan")
        ratio = across / within if within > 0 else float("inf")
        summary.update({f"{v}_within": within, f"{v}_across": across, f"{v}_ratio": ratio})
        if ratio > factor:
            _flag(flags, date_b, "month_boundary", v, "warn", ratio,
                  f"{ym_a}->{ym_b}: step {across:.4g} vs within-month {within:.4g} (> {factor}x)")
    return summary, flags


# --------------------------------------------------------------------------
# Run level
# --------------------------------------------------------------------------
def summarize(day_summaries: pd.DataFrame, flags: pd.DataFrame) -> dict:
    """Small run-level digest for the manifest and the QA log."""
    hashes = day_summaries["mask_hash"].value_counts() if len(day_summaries) else pd.Series(dtype=int)
    out = {
        "days_checked": int(len(day_summaries)),
        "months_checked": int(day_summaries["yyyymm"].nunique()) if len(day_summaries) else 0,
        "distinct_ocean_masks": int(hashes.size),
        "ocean_cells_range": ([int(day_summaries["ocean_cells"].min()), int(day_summaries["ocean_cells"].max())]
                              if len(day_summaries) else None),
        "n_flags": int(len(flags)),
        "n_errors": int((flags["severity"] == "error").sum()) if len(flags) else 0,
    }
    if len(flags):
        out["flags_by_check"] = (flags.groupby(["check", "var", "severity"]).size()
                                 .rename("n_days").reset_index().to_dict("records"))
    return out