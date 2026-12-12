"""Tabular predictors for a 15-minute-ahead forecast issued at time ``t``.

Everything here is known at ``t``: recent power (as clear-sky index), where the sun will be
at ``t + 15 min``, the clear-sky power at both times, and the latest NOAA GFS weather forecast
for ``t + 15 min``. Missing GFS values (about 12% of cases) are filled with training means
and flagged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FRAME_LAGS, GFS_VARIABLES, HORIZON
from .solar import ClearSky, clear_sky_index, local_standard_time, solar_position

HISTORY_FEATURES = [f"k_lag{lag}" for lag in FRAME_LAGS] + ["k_trend", "pv_now", "pv_clear_now", "pv_clear_target"]
SUN_FEATURES = ["cos_zenith", "sin_azimuth", "cos_azimuth", "sin_doy", "cos_doy"]
WEATHER_FEATURES = [*GFS_VARIABLES, "gfs_missing"]


def history_and_sun(issue_times, power_by_lag: dict[int, np.ndarray], clear_sky: ClearSky,
                    horizon: int = HORIZON) -> pd.DataFrame:
    """Power-history and sun-geometry features.

    Args:
        issue_times: Aware times ``t`` at which forecasts are issued.
        power_by_lag: ``{lag_minutes: power (kW) at t - lag}`` for every lag in ``FRAME_LAGS``.
        clear_sky: Clear-sky power model.
    """
    t = pd.DatetimeIndex(issue_times)
    target = t + pd.Timedelta(minutes=horizon)
    out = {}
    for lag in FRAME_LAGS:
        cs = clear_sky(t - pd.Timedelta(minutes=lag))
        out[f"k_lag{lag}"] = clear_sky_index(power_by_lag[lag], cs)
    out["k_trend"] = out[f"k_lag{FRAME_LAGS[-1]}"] - out[f"k_lag{FRAME_LAGS[0]}"]
    out["pv_now"] = np.asarray(power_by_lag[0], float)
    out["pv_clear_now"] = clear_sky(t)
    out["pv_clear_target"] = clear_sky(target)
    sun = solar_position(target)
    out["cos_zenith"] = np.cos(np.radians(sun["zenith"].to_numpy()))
    az = np.radians(sun["azimuth"].to_numpy())
    out["sin_azimuth"], out["cos_azimuth"] = np.sin(az), np.cos(az)
    doy = 2 * np.pi * local_standard_time(target).day_of_year.to_numpy() / 365.25
    out["sin_doy"], out["cos_doy"] = np.sin(doy), np.cos(doy)
    return pd.DataFrame(out)


def weather(gfs_features: pd.DataFrame, fill: dict[str, float]) -> pd.DataFrame:
    """GFS predictors with missing values filled by ``fill`` (training means) and flagged."""
    df = gfs_features[list(GFS_VARIABLES)].copy()
    df["gfs_missing"] = df.isna().any(axis=1).astype(float)
    return df.fillna(fill)


def smart_persistence(features: pd.DataFrame) -> np.ndarray:
    """The standard reference forecast: today's clear-sky index stays as it is now."""
    return features["k_lag0"].to_numpy() * features["pv_clear_target"].to_numpy()
