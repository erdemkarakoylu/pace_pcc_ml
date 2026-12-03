# src/phyx/pipeline/data_utils.py
from pathlib import Path
import re
from typing import Sequence, Mapping, Tuple, List, Dict

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# SeaBASS helpers (column discovery)
# --------------------------------------------------------------------------

_RRS_COL_PAT = re.compile(r"^rrs[_-](\d+(?:p\d+)?)$", re.IGNORECASE)


def parse_seabass_wavelengths(columns: Sequence[str]) -> Dict[str, float]:
    """
    Parse SeaBASS-style Rrs column names to wavelengths (nm).

    Accepts labels like 'rrs_443' or 'rrs_443p5' (where 'p' encodes a decimal point).

    Parameters
    ----------
    columns : Sequence[str]
        Column names from a parsed SeaBASS table.

    Returns
    -------
    dict
        Mapping from column name → wavelength (nm) as float.
    """
    out: Dict[str, float] = {}
    for c in columns:
        m = _RRS_COL_PAT.match(str(c))
        if not m:
            continue
        wl_txt = m.group(1).replace("p", ".")
        try:
            out[c] = float(wl_txt)
        except ValueError:
            # skip unparsable labels
            pass
    return out


def find_shared_scalar_features(
    seabass_df: pd.DataFrame | None,
    env_df: pd.DataFrame | None,
    exclude: Sequence[str] = ("date_time", "year", "month", "day", "hour", "minute", "second"),
) -> List[str]:
    """
    Determine scalar (non-spectral) features common to the SeaBASS table and env DataFrame.

    Parameters
    ----------
    seabass_df : DataFrame or None
        Parsed SeaBASS table (may include lat, lon, solz, etc.). If None, all env_df columns
        (minus `exclude`) are returned.
    env_df : DataFrame or None
        Candidate environmental features DataFrame (e.g., lat, lon, solz, T, S, etc.).
    exclude : Sequence[str]
        Column names to omit from consideration.

    Returns
    -------
    list of str
        Sorted list of shared scalar feature names.
    """
    if env_df is None or env_df.empty:
        return []
    env_cols = set(env_df.columns) - set(exclude)
    if seabass_df is None:
        return sorted(env_cols)

    sb_cols = set(seabass_df.columns) - set(exclude)
    bad_prefixes = ("rrs_", "rrs-", "aph_", "lw_", "lt_")
    scalars = [c for c in env_cols.intersection(sb_cols) if not c.lower().startswith(bad_prefixes)]
    return sorted(scalars)


# --------------------------------------------------------------------------
# Datetime utility (optional, for SeaBASS tables or others)
# --------------------------------------------------------------------------

def add_datetime_column(
    df: pd.DataFrame,
    *,
    year: str = "year",
    month: str = "month",
    day: str = "day",
    hour: str = "hour",
    minute: str = "minute",
    second: str = "second",
    out: str = "date_time",
    drop_parts: bool = False,
    tz: str | None = None,
) -> pd.DataFrame:
    """
    Create a single datetime column from year/month/day[/hour/minute/second].

    Missing time components default to 0. Invalid rows become NaT. If `tz` is
    provided, the result is localized (not converted) to that timezone.

    Parameters
    ----------
    df : DataFrame
        Input DataFrame (modified in-place and also returned).
    year, month, day, hour, minute, second : str, optional
        Column names for components. If a time column is absent in df, it is
        assumed to be 0.
    out : str, default 'date_time'
        Name of the output datetime column.
    drop_parts : bool, default False
        If True, drop the original component columns.
    tz : str or None, default None
        Timezone string (e.g., 'UTC', 'America/New_York') to localize the result.

    Returns
    -------
    DataFrame
        The same DataFrame, with a new `out` column.
    """
    # Required date parts
    for c in (year, month, day):
        if c not in df.columns:
            raise KeyError(f"Required column missing: {c}")

    parts = {
        "Y": df[year],
        "M": df[month],
        "D": df[day],
        "h": df[hour] if hour in df.columns else 0,
        "m": df[minute] if minute in df.columns else 0,
        "s": df[second] if second in df.columns else 0,
    }

    # Normalize types
    for k, v in parts.items():
        if not isinstance(v, (int, float, np.integer, np.floating)):
            parts[k] = pd.to_numeric(v, errors="coerce")

    dt = pd.to_datetime(
        dict(year=parts["Y"], month=parts["M"], day=parts["D"],
             hour=parts["h"], minute=parts["m"], second=parts["s"]),
        errors="coerce",
    )

    if tz is not None:
        dt = dt.dt.tz_localize(tz, nonexistent="NaT", ambiguous="NaT")

    df[out] = dt

    if drop_parts:
        to_drop = [c for c in (year, month, day, hour, minute, second) if c in df.columns]
        df.drop(columns=to_drop, inplace=True)

    return df


# --------------------------------------------------------------------------
# SeaBASS → simulation grid (int-nm) renaming & inference prep
# --------------------------------------------------------------------------

def _extract_seabass_rrs_map(columns: Sequence[str]) -> Dict[str, float]:
    """Internal: return {original_col -> wavelength_nm(float)} from SeaBASS-style names."""
    return parse_seabass_wavelengths(columns)


def _nearest_sim_wavelengths(
    wl_values: Sequence[float],
    sim_grid_nm: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Map float wavelengths to nearest integer nm on the simulation grid."""
    sim_grid_nm = np.asarray(sim_grid_nm, dtype=int)
    wl_values = np.asarray(wl_values, dtype=float)
    idx = np.abs(sim_grid_nm[None, :] - wl_values[:, None]).argmin(axis=1)
    return sim_grid_nm[idx]


def rename_seabass_rrs_to_sim_grid(
    seabass_df: pd.DataFrame,
    sim_grid_nm: Sequence[int] | np.ndarray,
    *,
    agg: str = "mean",
    keep_original: bool = False,
) -> Tuple[pd.DataFrame, Dict[int, List[str]]]:
    """
    Create a copy of `seabass_df` whose Rrs columns are renamed to integer wavelengths
    from the simulation grid (e.g., 250..750). If multiple SeaBASS bands map to the same
    integer nm, aggregate them (mean/median/max/min).

    Parameters
    ----------
    seabass_df : DataFrame
        Parsed SeaBASS table with columns like rrs_443, rrs_443p5, etc.
    sim_grid_nm : Sequence[int] or array
        Available integer wavelengths in your simulation (e.g., X_rrs.columns if numeric).
    agg : {'mean','median','max','min'}, default 'mean'
        Aggregation used when multiple SB columns map to the same int wavelength.
    keep_original : bool, default False
        If True, keep the original rrs_* columns and add the int-named columns alongside.
        If False, return a frame containing only the renamed (int) Rrs columns plus
        all non-Rrs columns.

    Returns
    -------
    df_out : DataFrame
        Copy of seabass_df with Rrs columns renamed to int wavelengths on the sim grid.
    mapping : dict[int, list[str]]
        For each int wavelength, which original SB columns were combined.
    """
    if agg not in {"mean", "median", "max", "min"}:
        raise ValueError("agg must be one of {'mean','median','max','min'}")

    sb_map = _extract_seabass_rrs_map(seabass_df.columns)  # {col -> float wl}
    if not sb_map:
        raise ValueError("No SeaBASS-style Rrs columns found (rrs_*).")

    sb_cols = list(sb_map.keys())
    sb_wls  = np.array([sb_map[c] for c in sb_cols], dtype=float)
    sim_wls = _nearest_sim_wavelengths(sb_wls, sim_grid_nm)  # int wavelengths

    # Group original columns by target int wavelength
    mapping: Dict[int, List[str]] = {}
    for col, tgt in zip(sb_cols, sim_wls):
        mapping.setdefault(int(tgt), []).append(col)

    # Build aggregated Rrs block with int column names
    rrs_blocks = []
    for tgt_nm, cols in mapping.items():
        block = seabass_df[cols]
        if len(cols) == 1:
            agg_series = block.iloc[:, 0]
        else:
            if agg == "mean":
                agg_series = block.mean(axis=1)
            elif agg == "median":
                agg_series = block.median(axis=1)
            elif agg == "max":
                agg_series = block.max(axis=1)
            else:  # 'min'
                agg_series = block.min(axis=1)
        rrs_blocks.append(agg_series.rename(int(tgt_nm)))

    rrs_new = pd.concat(rrs_blocks, axis=1)
    rrs_new = rrs_new.reindex(sorted(rrs_new.columns), axis=1)

    if keep_original:
        df_out = seabass_df.copy()
        for c in rrs_new.columns:
            df_out[c] = rrs_new[c].values
        return df_out, mapping
    else:
        non_rrs = [c for c in seabass_df.columns if c not in sb_cols]
        df_out = pd.concat([seabass_df[non_rrs].copy(), rrs_new], axis=1)
        return df_out, mapping


def prepare_inference_from_seabass(
    seabass_df: pd.DataFrame,
    env_keep: Sequence[str] = (),
) -> Tuple[pd.DataFrame, List[str], Dict]:
    """
    Build an inference matrix directly from the parsed SeaBASS table
    (keep SeaBASS Rrs names).

    Parameters
    ----------
    seabass_df : DataFrame
        Parsed SeaBASS table (Rrs_* columns + optional env features).
    env_keep : Sequence[str], optional
        Scalar env features to append if present (e.g., ['lat','lon']).

    Returns
    -------
    X : DataFrame
        Inference matrix; columns are SeaBASS Rrs_* plus env_keep.
    feature_cols : list[str]
        Ordered list of feature names.
    meta : dict
        Info about counts and env used.
    """
    rrs_cols = [c for c in seabass_df.columns if str(c).lower().startswith("rrs")]
    parts = [seabass_df[rrs_cols].copy()]
    env_used: List[str] = []
    if env_keep:
        env_used = [c for c in env_keep if c in seabass_df.columns]
        if env_used:
            parts.append(seabass_df[env_used])
    X = pd.concat(parts, axis=1)
    feature_cols = list(X.columns)
    meta = {"n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "env_used": env_used}
    return X, feature_cols, meta


def prepare_inference_from_seabass_to_sim_grid(
    seabass_df: pd.DataFrame,
    sim_grid_nm: Sequence[int] | np.ndarray,
    env_keep: Sequence[str] = (),
    *,
    agg: str = "mean",
) -> Tuple[pd.DataFrame, List[int | str], Dict]:
    """
    Build an inference matrix from SeaBASS by renaming/aggregating Rrs to **int**
    wavelengths on your simulation grid (to match `X_rrs` that uses int64 columns).

    Parameters
    ----------
    seabass_df : DataFrame
        Parsed SeaBASS table containing rrs_* columns and optional env features.
    sim_grid_nm : Sequence[int] or array
        Integer wavelengths used by your simulated X_rrs (e.g., X_rrs.columns if numeric).
    env_keep : Sequence[str], optional
        Scalar env features (e.g., ['lat']) to include if present.
    agg : {'mean','median','max','min'}, default 'mean'
        Aggregation for collisions (multiple SB bands → same int nm).

    Returns
    -------
    X : DataFrame
        Inference matrix; columns are sorted int wavelengths plus env_keep.
    feature_cols : list[int | str]
        Ordered list of wavelength ints followed by env feature names.
    meta : dict
        Info about mapping and counts.
    """
    sb_int, mapping = rename_seabass_rrs_to_sim_grid(
        seabass_df, sim_grid_nm, agg=agg, keep_original=False
    )

    # Split out Rrs (int columns) vs env
    int_rrs_cols = [c for c in sb_int.columns if isinstance(c, (int, np.integer))]
    int_rrs_cols = sorted(int_rrs_cols)

    parts = [sb_int[int_rrs_cols]]
    env_used: List[str] = []
    if env_keep:
        env_used = [c for c in env_keep if c in sb_int.columns]
        if env_used:
            parts.append(sb_int[env_used])

    X = pd.concat(parts, axis=1)
    feature_cols: List[int | str] = int_rrs_cols + env_used
    meta = {
        "n_samples": int(X.shape[0]),
        "n_rrs": int(len(int_rrs_cols)),
        "env_used": env_used,
        "mapping": mapping,
    }
    return X, feature_cols, meta


# --- SeaBASS .sb reader: returns (sb_full, sb_inputs) ----------------------
def read_seabass_sb(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read a SeaBASS .sb file that has a /begin_header ... /end_header block and
    a comma-delimited body. Uses the /fields= line for column labels.

    Returns
    -------
    sb_full : DataFrame
        Full parsed table with normalized Rrs column names (rrs_443, rrs_443p5, ...).
    sb_inputs : DataFrame
        Subset containing only Rrs_* columns plus common env columns if present
        (lat, lon, year, month, day, hour, minute, second).
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    # locate header bounds
    try:
        i_beg = next(i for i, line in enumerate(text) if line.strip().lower() == "/begin_header")
        i_end = next(i for i, line in enumerate(text) if line.strip().lower() == "/end_header")
    except StopIteration:
        raise ValueError("Could not find /begin_header or /end_header in file.")

    header = text[i_beg:i_end+1]

    # parse /fields= line
    fields_line = next((ln for ln in header if ln.strip().lower().startswith("/fields=")), None)
    if fields_line is None:
        raise ValueError("Missing /fields= line in header.")
    raw_fields = fields_line.split("=", 1)[1].strip()

    # fields may be space- or comma-separated depending on writer; normalize to commas
    if ("," not in raw_fields) and (" " in raw_fields):
        cols = [c for c in raw_fields.split() if c]
    else:
        cols = [c.strip() for c in raw_fields.split(",")]

    # read body (comma-delimited)
    sb = pd.read_csv(
        path,
        skiprows=i_end + 1,
        header=None,
        names=cols,
        sep=",",
        na_values=["NA", "NaN", "-999", "-9999", "nan", ""],
        engine="python",
    )

    # normalize Rrs column names: rrs_443.5 -> rrs_443p5 ; ensure lowercase rrs_
    def _norm_rrs(col: str) -> str:
        s = str(col).strip()
        if re.match(r"(?i)^rrs[_-]", s):
            # enforce rrs_ prefix, keep band, replace '.' with 'p'
            band = re.sub(r"(?i)^rrs[_-]", "", s)
            band = band.replace(".", "p")
            return f"rrs_{band.lower()}"
        return s

    sb.columns = [_norm_rrs(c) for c in sb.columns]

    # pick Rrs + common env (only if present)
    rrs_cols = [c for c in sb.columns if str(c).lower().startswith("rrs_")]
    env_candidates = ["lat", "lon", "year", "month", "day", "hour", "minute", "second"]
    env_cols = [c for c in env_candidates if c in sb.columns]

    sb_full = sb
    sb_inputs = sb[rrs_cols + env_cols].copy()

    return sb_full, sb_inputs