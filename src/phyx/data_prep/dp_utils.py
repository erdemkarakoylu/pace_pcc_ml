import numpy as np
import pandas as pd
import xarray as xr
from typing import Optional, Sequence, Tuple, Dict

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _open_pace_groups(
    pace_file: str,
    group_geo: str = "geophysical_data",
    group_nav: str = "navigation_data",
    group_bands: str = "sensor_band_parameters",
    chunks: Optional[Dict[str, int]] = None,
) -> Tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    if chunks is None:
        chunks = {"number_of_lines": 64, "pixels_per_line": 256, "wavelength_3d": 64}
    ds_geo = xr.open_dataset(pace_file, group=group_geo, chunks=chunks)
    ds_nav = xr.open_dataset(pace_file, group=group_nav, chunks=chunks)
    ds_bands = xr.open_dataset(pace_file, group=group_bands)  # tiny; no chunks needed
    return ds_geo, ds_nav, ds_bands

def _read_bands_nm_from_sensor_band_parameters(ds_bands: xr.Dataset) -> np.ndarray:
    if "wavelength_3d" not in ds_bands.coords:
        raise KeyError("sensor_band_parameters missing 'wavelength_3d' coordinate.")
    da = ds_bands.coords["wavelength_3d"]
    vals = np.asarray(da.values, dtype=float)
    # Normalize to nm if units indicate micrometers (just in case)
    units = (da.attrs.get("units") or "").lower()
    if units in {"um", "micrometer", "micrometers", "micron", "microns"}:
        vals = vals * 1000.0
    return vals

def _format_band_names(wl_nm: np.ndarray) -> Sequence[str]:
    """Human/column-friendly band names (as strings)."""
    out = []
    for w in wl_nm:
        # If it's (almost) an integer, no decimals; else one decimal.
        r = round(w)
        if abs(w - r) < 0.05:
            out.append(str(int(r)))
        else:
            out.append(f"{w:.1f}")
    return out

def _stack_pixel(da: xr.DataArray) -> xr.DataArray:
    # stack (number_of_lines, pixels_per_line) → 'pixel'
    return da.stack(pixel=("number_of_lines", "pixels_per_line"))

# ------------------------------------------------------------
# Main builder
# ------------------------------------------------------------
def build_prediction_frames_from_pace(
    pace_file: str,
    temp: Optional[Sequence] = 20.0,   # scalar default; can pass 1D array/Series len == n_pixels
    min_valid_fraction: float = 0.0,   # keep wavelengths with > this fraction finite values
    require_all_wavelengths: bool = False,  # drop pixels with any NaN across kept wavelengths
    chunks: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Returns:
      df_env: DataFrame with columns ['lat', 'temp'], index 'pixel'
      df_rrs: DataFrame with wavelength columns named by band center (strings), index 'pixel'
      info:   dict with wavelength vector and validity fractions
    """
    # 1) Open datasets
    ds_geo, ds_nav, ds_bands = _open_pace_groups(pace_file, chunks=chunks)

    # 2) Read band centers from sensor_band_parameters and attach to geophysical_data
    wl_nm = _read_bands_nm_from_sensor_band_parameters(ds_bands)  # shape (W,)
    w_dim = ds_geo.sizes.get("wavelength_3d")
    if w_dim is None:
        raise ValueError("geophysical_data missing 'wavelength_3d' dimension.")
    if len(wl_nm) != w_dim:
        raise ValueError(
            f"Band count mismatch: sensor_band_parameters has {len(wl_nm)} bands, "
            f"geophysical_data wavelength_3d has {w_dim}."
        )
    ds_geo = ds_geo.assign_coords(wavelength_3d=("wavelength_3d", wl_nm))

    # 3) Compute per-wavelength valid fraction to optionally filter bands
    if "Rrs" not in ds_geo.data_vars:
        raise KeyError("geophysical_data missing 'Rrs' variable.")
    # Fraction of finite values per band across the image:
    valid_frac = np.isfinite(ds_geo["Rrs"]).mean(dim=("number_of_lines", "pixels_per_line")).compute().values
    keep_mask = valid_frac > min_valid_fraction
    kept_wavelengths = wl_nm[keep_mask]
    kept_idx = np.where(keep_mask)[0]

    # 4) Build df_env (lat + temp) on a flat pixel index
    if "latitude" not in ds_nav.data_vars:
        raise KeyError("navigation_data missing 'latitude' variable.")
    lat = _stack_pixel(ds_nav["latitude"]).compute().astype("float32")  # (pixel,)
    n_pixels = lat.sizes["pixel"]

    if np.isscalar(temp):
        temp_arr = np.full(n_pixels, float(temp), dtype="float32")
    else:
        temp_arr = np.asarray(temp)
        if temp_arr.shape[0] != n_pixels:
            raise ValueError(f"`temp` length {temp_arr.shape[0]} != number of pixels {n_pixels}.")
        temp_arr = temp_arr.astype("float32")

    df_env = pd.DataFrame({"lat": lat.values, "temp": temp_arr}, index=pd.RangeIndex(n_pixels, name="pixel"))

    # 5) Build df_rrs (wide; one column per kept wavelength)
    rrs = ds_geo["Rrs"].isel(wavelength_3d=kept_idx)   # (lines, pixels, kept_W)
    rrs_pix = _stack_pixel(rrs).transpose("pixel", "wavelength_3d")
    rrs_mat = rrs_pix.compute().values.astype("float32")  # (pixel, kept_W)

    col_names = _format_band_names(kept_wavelengths)
    df_rrs = pd.DataFrame(rrs_mat, columns=col_names, index=df_env.index)

    # 6) Optionally drop pixels with any NaN across the kept wavelengths
    if require_all_wavelengths:
        good = np.isfinite(rrs_mat).all(axis=1)
        df_rrs = df_rrs.loc[good]
        df_env = df_env.loc[good]

    info = {
        "wavelengths_nm": wl_nm,
        "valid_fraction_per_wavelength": valid_frac,  # aligned to wl_nm order
        "kept_mask": keep_mask,
        "kept_wavelengths_nm": kept_wavelengths,
        "kept_column_names": col_names,
        "n_pixels": len(df_env),
        "n_kept_wavelengths": len(kept_wavelengths),
    }
    return df_env, df_rrs, info
