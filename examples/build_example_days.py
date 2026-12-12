"""Rebuild the bundled example days (src/skycast/assets/example_days.npz) from SKIPP'D.

Keeps four official test days - two sunny, two cloudy - with power every minute, sky images
every 5 minutes (all a forecast issued every 5 minutes needs) and the GFS runs that cover them.

Run:  python examples/build_example_days.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from skycast.data import prepare

DAYS = {"2017-10-22": "sunny", "2019-07-14": "sunny", "2017-09-20": "cloudy", "2019-05-27": "cloudy"}
OUT = Path(__file__).resolve().parents[1] / "src" / "skycast" / "assets" / "example_days.npz"


def main() -> None:
    data = prepare()
    meta = data.meta[data.meta["split"] == "test"].copy()
    local = pd.DatetimeIndex(meta["time"]).tz_convert("US/Pacific")
    meta["day"] = local.strftime("%Y-%m-%d")
    meta = meta[meta["day"].isin(list(DAYS))]
    rounded = pd.DatetimeIndex(meta["time"]).tz_convert("UTC").round("min")
    on_grid = np.asarray(rounded.minute % 5 == 0)
    rows = meta.index.to_numpy()[on_grid]
    rounded_grid = rounded[on_grid]
    keep = ~pd.Index(rounded_grid).duplicated()
    images = np.asarray(data.images[rows[keep]])
    image_time = rounded_grid[keep]

    gfs = data.gfs.copy()
    for c in ("creation_time", "forecast_time"):
        gfs[c] = pd.to_datetime(gfs[c], utc=True)
    start = pd.Timestamp(min(DAYS), tz="US/Pacific").tz_convert("UTC") - pd.Timedelta(days=1)
    day_starts = [pd.Timestamp(d, tz="US/Pacific").tz_convert("UTC") for d in DAYS]
    sel = np.zeros(len(gfs), bool)
    for d0 in day_starts:
        created = gfs["creation_time"]
        sel |= (created >= d0 - pd.Timedelta(hours=12)) & (created < d0 + pd.Timedelta(days=1))
    gfs = gfs[sel & (gfs["creation_time"] >= start)]
    cols = ["creation_time", "forecast_time"] + [c for c in gfs.columns if c.endswith("_linear")]
    power_time = pd.DatetimeIndex(meta["time"]).tz_convert("UTC").tz_localize(None)
    payload = {
        "power_time": power_time.to_numpy().astype("datetime64[s]"),
        "power_pv": meta["pv"].to_numpy(np.float32),
        "power_kind": meta["day"].map(DAYS).to_numpy().astype("U6"),
        "images": images,
        "image_time": image_time.tz_localize(None).to_numpy().astype("datetime64[s]"),
        "gfs_columns": np.array(cols),
    }
    for c in cols:
        v = gfs[c]
        payload[f"gfs_{c}"] = (v.dt.tz_localize(None).to_numpy().astype("datetime64[s]") if c.endswith("time")
                               else v.to_numpy(np.float32))
    np.savez_compressed(OUT, **payload)
    print(f"{len(meta)} power readings, {len(images)} images, {len(gfs)} GFS rows -> {OUT} "
          f"({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
