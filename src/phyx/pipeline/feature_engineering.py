from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from typing import Mapping, Sequence


from .data_utils import (
    parse_seabass_wavelengths,
    find_shared_scalar_features,
)

# ------------------------------
# Configs
# ------------------------------
@dataclass(frozen=True)
class ResampleConfig:
    """Spectral resampling config (1-nm sim → SeaBASS bands)."""
    use_gaussian_srf: bool = True
    srf_fwhm_nm: float = 5.0

@dataclass(frozen=True)
class NoiseConfig:
    """Wavelength-dependent noise + multiplicative jitter."""
    enable: bool = True
    base_snr_at_555: float = 500.0
    snr_trend_per_100nm: float = -80.0
    mult_jitter_sd: float = 0.01
    add_floor_sd: float = 1e-5
    random_state: int | None = 42

# ------------------------------
# Helpers
# ------------------------------
def _extract_sim_wavelength(col: str) -> float | None:
    """Parse wavelength from columns like 'rrs_443', 'rrs-490', or numeric-like names."""
    import re
    m = re.search(r"rrs[_-](\d+(?:\.\d+)?)", str(col), flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    # fallback: numeric column name
    try:
        return float(col)
    except Exception:
        return None

def resample_rrs(
    X_rrs: pd.DataFrame,
    seabass_rrs_map: Mapping[str, float],
    cfg: ResampleConfig,
) -> pd.DataFrame:
    """Resample 1-nm simulated spectra to SeaBASS target wavelengths (nearest, optional SRF)."""
    sim_cols, sim_wls = [], []
    for c in X_rrs.columns:
        wl = _extract_sim_wavelength(c)
        if wl is not None:
            sim_cols.append(c)
            sim_wls.append(wl)
    if not sim_cols:
        raise ValueError("resample_rrs: no spectral columns detected in X_rrs")

    order = np.argsort(sim_wls)
    sim_cols = [sim_cols[i] for i in order]
    sim_wls = np.asarray(sim_wls, float)[order]
    sim_mat = X_rrs[sim_cols].to_numpy(float)

    if cfg.use_gaussian_srf:
        sigma_nm = cfg.srf_fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        sim_mat = gaussian_filter1d(sim_mat, sigma=sigma_nm, axis=1, mode="nearest")

    if not seabass_rrs_map:
        raise ValueError("resample_rrs: empty seabass_rrs_map")
    target_cols = list(seabass_rrs_map.keys())
    target_wls = np.array([seabass_rrs_map[c] for c in target_cols], float)

    idx = np.abs(sim_wls[:, None] - target_wls[None, :]).argmin(axis=0)
    out = sim_mat[:, idx]
    return pd.DataFrame(out, columns=target_cols, index=X_rrs.index)

def add_rrs_noise(
    rrs_df: pd.DataFrame,
    seabass_rrs_map: Mapping[str, float],
    cfg: NoiseConfig,
) -> pd.DataFrame:
    """Add heteroscedastic additive noise and small multiplicative jitter."""
    if not cfg.enable:
        return rrs_df.copy()
    rng = np.random.default_rng(cfg.random_state)
    wls = np.array([seabass_rrs_map[c] for c in rrs_df.columns], float)[None, :]
    snr = cfg.base_snr_at_555 + (wls - 555.0) / 100.0 * cfg.snr_trend_per_100nm
    snr = np.clip(snr, 50.0, 2000.0)

    rrs = rrs_df.to_numpy(float)
    sigma_add = np.maximum(np.abs(rrs) / snr, cfg.add_floor_sd)
    eps_add = rng.normal(0.0, sigma_add)
    eps_mult = rng.normal(1.0, cfg.mult_jitter_sd, size=rrs.shape)
    noisy = (rrs * eps_mult) + eps_add
    return pd.DataFrame(noisy, columns=rrs_df.columns, index=rrs_df.index)

# ------------------------------
# Public API
# ------------------------------
def prepare_training_view(
    X_rrs: pd.DataFrame,
    X_env: pd.DataFrame | None,
    seabass_rrs_map: Mapping[str, float],
    env_keep: Sequence[str] = (),
    resample_cfg: ResampleConfig | None = None,
    noise_cfg: NoiseConfig | None = None,
    add_noise: bool = True,
):
    """
    Resample → (optional) noise → concat env; return (X, feature_cols, meta).
    """
    if resample_cfg is None:
        resample_cfg = ResampleConfig()
    if noise_cfg is None:
        noise_cfg = NoiseConfig()

    X_rrs_res = resample_rrs(X_rrs, seabass_rrs_map, resample_cfg)
    if add_noise and noise_cfg.enable:
        X_rrs_res = add_rrs_noise(X_rrs_res, seabass_rrs_map, noise_cfg)

    parts = [X_rrs_res]
    env_used: list[str] = []
    if X_env is not None and env_keep:
        env_used = [c for c in env_keep if c in X_env.columns]
        if env_used:
            parts.append(X_env[env_used])
    X_out = pd.concat(parts, axis=1)
    feat_cols = list(X_rrs_res.columns) + env_used
    meta = {
        "n_samples": int(X_out.shape[0]),
        "n_rrs": int(len(X_rrs_res.columns)),
        "n_env": int(len(env_used)),
        "env_used": env_used,
        "resample_cfg": resample_cfg.__dict__,
        "noise_cfg": noise_cfg.__dict__ if add_noise else None,
    }
    return X_out, feat_cols, meta

__all__ = [
    "ResampleConfig",
    "NoiseConfig",
    "resample_rrs",
    "add_rrs_noise",
    "prepare_training_view",
]
