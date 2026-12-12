"""Run the bundled forecasters with ONNX Runtime (no PyTorch needed)."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FRAME_LAGS, HORIZON, Example, gfs_at
from .features import history_and_sun, smart_persistence, weather
from .solar import ClearSky

MODEL_LABELS = {
    "tabular": "Weather forecast + power history",
    "sky": "Sky camera only",
    "fusion": "Sky camera + weather + history",
}


class Forecaster:
    """15-minute-ahead PV power forecasts.

    Args:
        folder: Directory with ``tabular.onnx``, ``sky.onnx``, ``fusion.onnx`` and their
            ``.json`` sidecars (as written by :func:`skycast.train.export`). Defaults to the
            bundled models.
    """

    def __init__(self, folder: str | Path | None = None):
        import onnxruntime as ort

        if folder is None:
            with resources.as_file(resources.files("skycast").joinpath("models")) as p:
                folder = Path(p)
        folder = Path(folder)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sessions, self.info = {}, {}
        for kind in MODEL_LABELS:
            if (folder / f"{kind}.onnx").exists():
                self.sessions[kind] = ort.InferenceSession(str(folder / f"{kind}.onnx"), opts,
                                                           providers=["CPUExecutionProvider"])
                self.info[kind] = json.loads((folder / f"{kind}.json").read_text(encoding="utf-8"))
        if not self.sessions:
            raise FileNotFoundError(f"no models in {folder}")
        self.clear_sky = ClearSky.bundled()
        any_info = next(i for i in self.info.values() if i.get("tabular_features"))
        self.tabular_features: list[str] = any_info["tabular_features"]
        self.gfs_fill: dict[str, float] = any_info["gfs_fill"]

    def features(self, issue_times, power_by_lag: dict[int, np.ndarray], gfs: pd.DataFrame | None) -> pd.DataFrame:
        """Tabular features; ``gfs`` is a raw SKIPP'D-style GFS table (or ``None``: treated as missing)."""
        t = pd.DatetimeIndex(issue_times)
        hist = history_and_sun(t, power_by_lag, self.clear_sky)
        if gfs is not None and len(gfs):
            g = gfs_at(gfs, t, t + pd.Timedelta(minutes=HORIZON))
        else:
            g = pd.DataFrame(np.nan, index=range(len(t)), columns=list(self.gfs_fill))
        return pd.concat([hist, weather(g, self.gfs_fill)], axis=1)

    def predict(self, features: pd.DataFrame, frames: np.ndarray | None = None) -> pd.DataFrame:
        """Power forecasts (kW) of every available method.

        Args:
            features: Output of :meth:`features`.
            frames: ``(n, 3, 64, 64, 3)`` uint8 sky images at ``t - 10``, ``t - 5`` and ``t``
                minutes; image models are skipped if ``None``.
        """
        pcs = np.maximum(features["pv_clear_target"].to_numpy(), 1.0)
        out = {
            "persistence": features["pv_now"].to_numpy(),
            "smart persistence": smart_persistence(features),
        }
        tab = features[self.tabular_features].to_numpy(np.float32)
        img = None
        if frames is not None:
            f = np.asarray(frames)
            if f.shape[1:] != (len(FRAME_LAGS), 64, 64, 3):
                raise ValueError("frames must have shape (n, 3, 64, 64, 3)")
            img = f.transpose(0, 1, 4, 2, 3).reshape(len(f), -1, 64, 64).astype(np.float32)
        for kind, sess in self.sessions.items():
            feeds = {}
            if "images" in self.info[kind]["inputs"]:
                if img is None:
                    continue
                feeds["images"] = img
            if "tabular" in self.info[kind]["inputs"]:
                feeds["tabular"] = tab
            out[MODEL_LABELS[kind]] = sess.run(None, feeds)[0] * pcs
        return pd.DataFrame(out)

    def forecast_day(self, example: Example, day: str) -> pd.DataFrame:
        """Forecasts issued every 5 minutes through one bundled example day, with the actual power."""
        power = example.power[example.power["day"] == day]
        p = pd.Series(power["pv"].to_numpy(), index=pd.DatetimeIndex(power["time"]).tz_convert("UTC").round("min"))
        p = p[~p.index.duplicated()]
        img_t = pd.DatetimeIndex(example.image_times).tz_convert("UTC")
        img_pos = pd.Series(np.arange(len(img_t)), index=img_t)
        issue = img_t[img_t.tz_convert("US/Pacific").strftime("%Y-%m-%d") == day]
        rows, frames = [], []
        for t in issue:
            lags = [t - pd.Timedelta(minutes=lag) for lag in FRAME_LAGS]
            target = t + pd.Timedelta(minutes=HORIZON)
            if all(x in img_pos.index for x in lags) and all(x in p.index for x in [*lags, target]):
                rows.append(t)
                frames.append(example.images[[img_pos[x] for x in lags]])
        if not rows:
            return pd.DataFrame()
        issue = pd.DatetimeIndex(rows)
        power_by_lag = {lag: p.reindex(issue - pd.Timedelta(minutes=lag)).to_numpy() for lag in FRAME_LAGS}
        feats = self.features(issue, power_by_lag, example.gfs)
        pred = self.predict(feats, np.stack(frames))
        pred.insert(0, "actual", p.reindex(issue + pd.Timedelta(minutes=HORIZON)).to_numpy())
        pred.insert(0, "clear sky", feats["pv_clear_target"].to_numpy())
        pred.insert(0, "target_time", (issue + pd.Timedelta(minutes=HORIZON)).tz_convert("US/Pacific"))
        pred.insert(0, "issue_time", issue.tz_convert("US/Pacific"))
        return pred
