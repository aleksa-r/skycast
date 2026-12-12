"""Train the bundled models and reproduce the benchmark in the README (needs PyTorch).

1. Downloads SKIPP'D from Hugging Face (about 2.4 GB, cached) and decodes the sky images.
2. Builds 15-minute-ahead forecast cases with power history, sun position and GFS forecasts.
3. Trains three networks - weather & history, sky images only, images + weather & history -
   plus a gradient-boosting baseline, holding out the last 10% of training days for validation.
4. Scores everything on the 20 official SKIPP'D test days (10 sunny, 10 cloudy).
5. Exports the networks to src/skycast/models/ and the tables to docs/.

Run:  python examples/train_and_benchmark.py      (about an hour on a laptop CPU)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from skycast.data import FRAME_LAGS, HORIZON, build_samples, gfs_at, prepare
from skycast.evaluate import day_kinds, score
from skycast.features import (
    HISTORY_FEATURES,
    SUN_FEATURES,
    WEATHER_FEATURES,
    history_and_sun,
    smart_persistence,
    weather,
)
from skycast.solar import ClearSky
from skycast.train import TrainConfig, export, split_validation, train

ROOT = Path(__file__).resolve().parents[1]
TABULAR = HISTORY_FEATURES + SUN_FEATURES + WEATHER_FEATURES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--only", nargs="*", default=["tabular", "sky", "fusion"])
    args = parser.parse_args()

    data = prepare()
    meta = data.meta
    train_rows = (meta["split"] == "train").to_numpy()
    clear_sky = ClearSky.fit(meta["time"][train_rows], meta["pv"][train_rows])
    clear_sky.save(ROOT / "src" / "skycast" / "assets" / "clear_sky.npz")

    cases = build_samples(meta)
    issue = pd.DatetimeIndex(cases["issue_time"])
    pv = meta["pv"].to_numpy()
    hist = history_and_sun(issue, {lag: pv[cases[f"i_lag{lag}"]] for lag in FRAME_LAGS}, clear_sky)
    gfs = gfs_at(data.gfs, issue, issue + pd.Timedelta(minutes=HORIZON))
    is_train = (cases["split"] == "train").to_numpy()
    fill = gfs[is_train].mean().to_dict()
    X = pd.concat([hist, weather(gfs, fill)], axis=1)
    y = pv[cases["i_target"]]
    days = issue.tz_convert("US/Pacific").strftime("%Y-%m-%d").to_numpy()
    val = is_train & split_validation(np.where(is_train, days, ""))
    fit = is_train & ~val
    test = ~is_train
    frame_rows = cases[[f"i_lag{lag}" for lag in FRAME_LAGS]].to_numpy()
    tab = X[TABULAR].to_numpy(np.float32)
    pcs = X["pv_clear_target"].to_numpy()
    print(f"cases: fit {fit.sum()}, validation {val.sum()}, test {test.sum()}")

    predictions = {
        "persistence": X["pv_now"].to_numpy(),
        "smart persistence": smart_persistence(X),
    }
    from sklearn.ensemble import HistGradientBoostingRegressor

    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
    gbm.fit(tab[fit], (y / np.maximum(pcs, 1))[fit])
    predictions["gradient boosting: weather + history"] = gbm.predict(tab) * np.maximum(pcs, 1)

    models_dir = ROOT / "src" / "skycast" / "models"
    models_dir.mkdir(exist_ok=True)
    labels = {"tabular": "neural net: weather + history", "sky": "CNN: sky images only",
              "fusion": "CNN: sky images + weather + history"}
    cfg = TrainConfig(epochs=args.epochs)
    for kind in args.only:
        net = train(kind, y, pcs, fit, val,
                    tabular=tab if kind != "sky" else None,
                    images=data.images if kind != "tabular" else None,
                    frame_rows=frame_rows, config=cfg)
        export(net, kind, models_dir / f"{kind}.onnx", len(TABULAR),
               {"tabular_features": TABULAR if kind != "sky" else [], "gfs_fill": fill,
                "validation_rmse_kw": net.val_rmse, "train_config": cfg.__dict__})
        test_idx = np.flatnonzero(test)
        p = np.full(len(y), np.nan)
        p[test_idx] = net.predict_power(test_idx)
        predictions[labels[kind]] = p

    kinds = day_kinds(days[test], X["k_lag0"].to_numpy()[test])
    table = score({k: v[test] for k, v in predictions.items()}, y[test], kinds.reindex(days[test]).to_numpy())
    print(table.to_string(index=False))
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    table.to_csv(docs / "benchmark.csv", index=False)
    (docs / "test_days.json").write_text(json.dumps(kinds.to_dict(), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
