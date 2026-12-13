"""SKIPP'D: sky images, PV power and weather forecasts from Stanford University.

SKIPP'D (Nie et al., Solar Energy 2023; CC BY 4.0) pairs a fish-eye sky camera with the
power output of a 30-kW rooftop solar array, one 64 x 64 image and one power reading per
minute, March 2017 - October 2019, daylight hours. Twenty days (ten sunny, ten cloudy) are
held out as the official test set. The Hugging Face release (``solarbench/SKIPPD``) also
carries NOAA GFS weather forecasts for the site.

:func:`prepare` downloads the parquet files (about 2.4 GB) once and decodes the images
into a single uint8 memory-mapped array, so training never loads them all into RAM.
"""

from __future__ import annotations

import io
import os
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

HF_BASE = "https://huggingface.co/datasets/solarbench/SKIPPD/resolve/main/"
GROUND_FILES = [f"ground/train-0000{i}-of-00005.parquet" for i in range(5)] + ["ground/test-00000-of-00001.parquet"]
GFS_FILES = ["GFS/train-00000-of-00001.parquet", "GFS/test-00000-of-00001.parquet"]
#: GFS variables used as predictors (interpolated to the site, ``*_linear`` in SKIPP'D).
GFS_VARIABLES = (
    "downward_shortwave_radiation_flux",
    "total_cloud_cover_entire_atmosphere",
    "precipitable_water_entire_atmosphere",
    "relative_humidity_2m_above_ground",
    "temperature_2m_above_ground",
    "total_precipitation_surface",
    "u_component_of_wind_10m_above_ground",
    "v_component_of_wind_10m_above_ground",
)
FRAME_LAGS = (10, 5, 0)  # minutes before the forecast issue time
HORIZON = 15  # minutes ahead


def cache_dir() -> Path:
    path = Path(os.environ.get("SKYCAST_CACHE", Path.home() / ".cache" / "skycast"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(name: str) -> Path:
    target = cache_dir() / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        with urllib.request.urlopen(HF_BASE + name, timeout=600) as r, open(tmp, "wb") as fh:  # noqa: S310
            while chunk := r.read(1 << 22):
                fh.write(chunk)
        tmp.replace(target)
    return target


@dataclass
class Skippd:
    """The whole dataset: ``meta`` (time, pv, split) aligned row by row with ``images``."""

    meta: pd.DataFrame
    images: np.ndarray  # (n, 64, 64, 3) uint8, memory-mapped
    gfs: pd.DataFrame


def prepare(folder: str | Path | None = None) -> Skippd:
    """Download (once) and decode SKIPP'D into ``folder`` (default: the cache directory)."""
    import pyarrow.parquet as pq
    from PIL import Image

    folder = Path(folder) if folder else cache_dir()
    images_path, meta_path = folder / "images.npy", folder / "meta.parquet"
    if not (images_path.exists() and meta_path.exists()):
        files = [_download(f) for f in GROUND_FILES]
        n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        images = np.lib.format.open_memmap(images_path.with_suffix(".tmp.npy"), "w+", np.uint8, (n, 64, 64, 3))
        parts, k = [], 0
        for f in files:
            pf = pq.ParquetFile(f)
            for g in range(pf.num_row_groups):
                tb = pf.read_row_group(g).to_pandas()
                for item in tb["image"]:
                    images[k] = np.asarray(Image.open(io.BytesIO(item["bytes"])).convert("RGB"))
                    k += 1
                parts.append(pd.DataFrame({"time": tb["time"], "pv": tb["pv"].to_numpy(np.float32),
                                           "split": "test" if "test" in f.name else "train"}))
        images.flush()
        del images
        images_path.with_suffix(".tmp.npy").replace(images_path)
        pd.concat(parts, ignore_index=True).to_parquet(meta_path)
    gfs = pd.concat([pd.read_parquet(_download(f)) for f in GFS_FILES], ignore_index=True)
    return Skippd(pd.read_parquet(meta_path), np.load(images_path, mmap_mode="r"), gfs)


def gfs_at(gfs: pd.DataFrame, issue_times, target_times) -> pd.DataFrame:
    """GFS forecast for ``target_times`` from the latest run issued no later than ``issue_times``.

    Forecasts are linearly interpolated between the run's hourly steps. Using only runs that
    existed at issue time keeps the evaluation honest (no peeking at later forecasts). If that
    run does not cover the target time (its first step is an hour after issue), the values are
    missing, exactly as in training.
    """
    cols = [f"{v}_linear" for v in GFS_VARIABLES]

    def ns(values) -> np.ndarray:  # nanoseconds since epoch, whatever the input's unit or pandas version
        return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8

    created, valid = ns(gfs["creation_time"]), ns(gfs["forecast_time"])
    runs = np.unique(created)
    issue, target = ns(issue_times), ns(target_times)
    run_idx = np.searchsorted(runs, issue, side="right") - 1
    out = np.full((len(issue), len(cols)), np.nan)
    for r in np.unique(run_idx[run_idx >= 0]):
        sel = run_idx == r
        in_run = created == runs[r]
        order = np.argsort(valid[in_run])
        x = valid[in_run][order]
        for j, c in enumerate(cols):
            out[sel, j] = np.interp(target[sel], x, gfs[c].to_numpy(float)[in_run][order], left=np.nan, right=np.nan)
    df = pd.DataFrame(out, columns=list(GFS_VARIABLES))
    df["gfs_age_h"] = np.where(run_idx >= 0, (issue - runs[np.clip(run_idx, 0, None)]) / 3.6e12, np.nan)
    return df


def build_samples(meta: pd.DataFrame, lags=FRAME_LAGS, horizon: int = HORIZON) -> pd.DataFrame:
    """Forecast cases: rows of ``meta`` for each frame lag and for the target time.

    A case exists at issue time ``t`` when images/power are recorded at every ``t - lag``
    and at ``t + horizon`` in the same split. Times are matched to the nearest minute.
    """
    t = pd.DatetimeIndex(meta["time"]).tz_convert("UTC").round("min")
    key = pd.Series(np.arange(len(meta)), index=pd.MultiIndex.from_arrays([meta["split"].to_numpy(), t]))
    key = key[~key.index.duplicated()]

    def find(offset_min: int) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([meta["split"].to_numpy(), t + pd.Timedelta(minutes=offset_min)])
        return key.reindex(idx).to_numpy()

    cols = {f"i_lag{lag}": find(-lag) for lag in lags}
    cols["i_target"] = find(horizon)
    df = pd.DataFrame(cols)
    ok = df.notna().all(axis=1).to_numpy()
    df = df[ok].astype(np.int64).reset_index(drop=True)
    df.insert(0, "split", meta["split"].to_numpy()[ok])
    df.insert(0, "issue_time", meta["time"].to_numpy()[ok])
    return df


@dataclass
class Example:
    """Bundled demo days: power every minute, sky images every 5 minutes, GFS features."""

    power: pd.DataFrame  # time, pv, day, kind
    images: np.ndarray  # (n, 64, 64, 3) uint8
    image_times: pd.DatetimeIndex
    gfs: pd.DataFrame  # GFS rows for these days


def load_example() -> Example:
    """Four held-out test days (two sunny, two cloudy) shipped with the package."""
    ref = resources.files("skycast.assets").joinpath("example_days.npz")
    with resources.as_file(ref) as p, np.load(p, allow_pickle=False) as z:
        power = pd.DataFrame({
            "time": pd.to_datetime(z["power_time"], utc=True).tz_convert("US/Pacific"),
            "pv": z["power_pv"],
            "kind": z["power_kind"],
        })
        power["day"] = power["time"].dt.strftime("%Y-%m-%d")
        gfs = pd.DataFrame({c: z[f"gfs_{c}"] for c in z["gfs_columns"]})
        for c in ("creation_time", "forecast_time"):
            gfs[c] = pd.to_datetime(gfs[c], utc=True)
        return Example(power, z["images"], pd.to_datetime(z["image_time"], utc=True).tz_convert("US/Pacific"), gfs)
