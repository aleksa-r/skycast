"""Sun position and the empirical clear-sky power of the SKIPP'D solar array.

The sun's position comes from the NOAA solar-position equations (accuracy of about 0.01°,
far more than a 15-minute forecast needs), so no extra dependency is required.

*Clear-sky power* is what the array would produce under a cloudless sky at a given moment.
Dividing measured power by it gives the **clear-sky index** ``k`` (≈ 1 when sunny, < 1 under
clouds). Forecasting ``k`` instead of raw power removes the predictable daily and seasonal
arc of the sun, leaving the models to learn what clouds will do. The clear-sky power is
estimated from the data itself: for every day of the year and time of day, a high quantile
of the power measured within ±15 days over the training years. This "envelope" captures the
array's real orientation, shading and inverter limits without any panel specifications.
"""

from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd

#: The SKIPP'D sky camera and 30-kW PV array on the Stanford University campus.
LATITUDE, LONGITUDE = 37.427, -122.174
#: Local standard time (no daylight saving), so the sun's daily arc never jumps by an hour.
LOCAL_STANDARD_TZ = "Etc/GMT+8"
BIN_MINUTES = 5


def local_standard_time(times) -> pd.DatetimeIndex:
    """Timezone-aware times -> naive Pacific Standard Time (UTC-8)."""
    idx = pd.DatetimeIndex(times)
    if idx.tz is None:
        raise ValueError("times must be timezone-aware")
    return idx.tz_convert(LOCAL_STANDARD_TZ).tz_localize(None)


def solar_position(times, latitude: float = LATITUDE, longitude: float = LONGITUDE) -> pd.DataFrame:
    """Solar zenith and azimuth (degrees, azimuth clockwise from north) for aware times."""
    t = pd.DatetimeIndex(times).tz_convert("UTC")
    jd = t.to_julian_date().to_numpy()
    jc = (jd - 2451545.0) / 36525.0
    l0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360)
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    mr = np.radians(m)
    c = np.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) + np.sin(2 * mr) * (0.019993 - 0.000101 * jc) \
        + np.sin(3 * mr) * 0.000289
    true_long = l0 + c
    omega = 125.04 - 1934.136 * jc
    app_long = true_long - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    obliq = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60 \
        + 0.00256 * np.cos(np.radians(omega))
    decl = np.degrees(np.arcsin(np.sin(np.radians(obliq)) * np.sin(np.radians(app_long))))
    y = np.tan(np.radians(obliq / 2)) ** 2
    l0r = np.radians(l0)
    eq_time = 4 * np.degrees(
        y * np.sin(2 * l0r) - 2 * e * np.sin(mr) + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
        - 0.5 * y * y * np.sin(4 * l0r) - 1.25 * e * e * np.sin(2 * mr)
    )
    minutes_utc = t.hour.to_numpy() * 60 + t.minute.to_numpy() + t.second.to_numpy() / 60
    true_solar = np.mod(minutes_utc + eq_time + 4 * longitude, 1440)
    hour_angle = np.where(true_solar / 4 < 0, true_solar / 4 + 180, true_solar / 4 - 180)
    lat, dec, ha = np.radians(latitude), np.radians(decl), np.radians(hour_angle)
    cos_zen = np.clip(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha), -1, 1)
    zen = np.degrees(np.arccos(cos_zen))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(lat) - np.tan(dec) * np.cos(lat))) + 180
    return pd.DataFrame({"zenith": zen, "azimuth": np.mod(az, 360)}, index=pd.DatetimeIndex(times))


class ClearSky:
    """Empirical clear-sky power: a ``(366 days, 288 five-minute bins)`` table in kW."""

    def __init__(self, grid: np.ndarray):
        grid = np.asarray(grid, dtype=np.float64)
        if grid.shape != (366, 1440 // BIN_MINUTES):
            raise ValueError("grid must have shape (366, 288)")
        self.grid = np.nan_to_num(grid)

    @classmethod
    def fit(cls, times, power, quantile: float = 0.95, window_days: int = 15, smooth: float = 1.5) -> ClearSky:
        """Fit the envelope from a long power record (aware ``times``, ``power`` in kW)."""
        from scipy.ndimage import gaussian_filter

        lst = local_standard_time(times)
        doy = lst.day_of_year.to_numpy() - 1
        bins = ((lst.hour * 60 + lst.minute) // BIN_MINUTES).to_numpy()
        power = np.asarray(power, dtype=float)
        grid = np.full((366, 1440 // BIN_MINUTES), np.nan)
        for d in range(366):
            dist = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))
            sel = dist <= window_days
            q = pd.Series(power[sel]).groupby(bins[sel]).quantile(quantile)
            grid[d, q.index.to_numpy()] = q.to_numpy()
        # fill time-of-day bins without data (sparse records) from their neighbours
        grid = np.nan_to_num(pd.DataFrame(grid).T.interpolate(limit_area="inside").T.to_numpy())
        # smooth along time of day and (circularly) along the year
        tiled = np.concatenate([grid[-30:], grid, grid[:30]])
        tiled = gaussian_filter(tiled, sigma=(4 * smooth, smooth))
        return cls(np.clip(tiled[30:-30], 0, None))

    @classmethod
    def bundled(cls) -> ClearSky:
        """The envelope fitted on the SKIPP'D training years (shipped with the package)."""
        ref = resources.files("skycast.assets").joinpath("clear_sky.npz")
        with resources.as_file(ref) as p, np.load(p) as z:
            return cls(z["grid"])

    def __call__(self, times) -> np.ndarray:
        """Clear-sky power (kW) at aware ``times``, linearly interpolated within the day."""
        lst = local_standard_time(times)
        doy = lst.day_of_year.to_numpy() - 1
        x = (lst.hour.to_numpy() * 60 + lst.minute.to_numpy() + lst.second.to_numpy() / 60) / BIN_MINUTES - 0.5
        i0 = np.clip(np.floor(x).astype(int), 0, self.grid.shape[1] - 1)
        i1 = np.clip(i0 + 1, 0, self.grid.shape[1] - 1)
        w = np.clip(x - np.floor(x), 0, 1)
        return (1 - w) * self.grid[doy, i0] + w * self.grid[doy, i1]

    def save(self, path) -> None:
        np.savez_compressed(path, grid=self.grid.astype(np.float32))


def clear_sky_index(power, clear_sky_power, floor_kw: float = 1.0, cap: float = 1.6) -> np.ndarray:
    """``power / clear_sky_power``, made stable near sunrise and sunset."""
    return np.clip(np.asarray(power, float) / np.maximum(np.asarray(clear_sky_power, float), floor_kw), 0, cap)
