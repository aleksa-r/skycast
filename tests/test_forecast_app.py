from pathlib import Path

import numpy as np

from skycast.cli import main
from skycast.data import load_example
from skycast.forecast import MODEL_LABELS, Forecaster

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_forecast_day_beats_smart_persistence_on_cloudy_day():
    fc = Forecaster().forecast_day(load_example(), "2017-09-20")
    assert len(fc) > 50 and set(MODEL_LABELS.values()) <= set(fc.columns)
    rmse = {m: np.sqrt(np.mean((fc[m] - fc["actual"]) ** 2)) for m in fc.columns[4:]}
    assert rmse[MODEL_LABELS["fusion"]] < rmse["smart persistence"]
    assert (fc[MODEL_LABELS["fusion"]] >= -0.5).all()


def test_predict_without_images_skips_image_models():
    f = Forecaster()
    ex = load_example()
    fc = f.forecast_day(ex, "2019-07-14").iloc[:3]
    assert len(fc) == 3
    import pandas as pd

    t = pd.DatetimeIndex(fc["issue_time"])
    feats = f.features(t, {lag: np.full(3, 10.0) for lag in (10, 5, 0)}, None)
    out = f.predict(feats)
    assert MODEL_LABELS["tabular"] in out and MODEL_LABELS["sky"] not in out
    assert feats["gfs_missing"].eq(1).all()


def test_cli_demo(capsys):
    main(["demo", "--day", "2019-05-27"])
    assert "skill" in capsys.readouterr().out


def test_app_runs_headless():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
    assert "SkyCast" in at.title[0].value
