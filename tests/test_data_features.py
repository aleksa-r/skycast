import numpy as np
import pandas as pd

from skycast.data import FRAME_LAGS, build_samples, gfs_at, load_example
from skycast.evaluate import day_kinds, score
from skycast.features import HISTORY_FEATURES, SUN_FEATURES, history_and_sun, smart_persistence
from skycast.solar import ClearSky


def test_example_days():
    ex = load_example()
    assert set(ex.power["kind"]) == {"sunny", "cloudy"} and ex.power["day"].nunique() == 4
    assert ex.images.shape[1:] == (64, 64, 3) and len(ex.images) == len(ex.image_times)
    assert (pd.DatetimeIndex(ex.image_times).minute % 5 == 0).all()


def test_build_samples_requires_all_frames():
    t = pd.date_range("2018-05-01 10:00", periods=40, freq="1min", tz="US/Pacific")
    meta = pd.DataFrame({"time": t.delete(20), "pv": 1.0, "split": "train"})  # 10:20 missing
    s = build_samples(meta)
    issue = pd.DatetimeIndex(s["issue_time"])
    assert issue.min() == t[10] and issue.max() == t[-16]
    gap = pd.Timestamp("2018-05-01 10:20", tz="US/Pacific")
    for lag in (*FRAME_LAGS, -15):
        assert not (issue - pd.Timedelta(minutes=lag) == gap).any()


def test_gfs_uses_only_past_runs():
    ex = load_example()
    t = pd.DatetimeIndex(["2019-07-14 12:00"]).tz_localize("US/Pacific")
    g = gfs_at(ex.gfs, t, t + pd.Timedelta(minutes=15))
    assert g["gfs_age_h"].iloc[0] >= 0
    assert g["total_cloud_cover_entire_atmosphere"].notna().all()  # datetime units must line up
    early = gfs_at(ex.gfs, t - pd.Timedelta(days=400), t)
    assert early.drop(columns="gfs_age_h").isna().all(axis=None)


def test_features_and_smart_persistence():
    t = pd.DatetimeIndex(["2018-06-21 12:00", "2018-06-21 13:00"]).tz_localize("US/Pacific")
    cs = ClearSky.bundled()
    power = {lag: cs(t - pd.Timedelta(minutes=lag)) * 0.5 for lag in FRAME_LAGS}
    f = history_and_sun(t, power, cs)
    assert list(f.columns) == HISTORY_FEATURES + SUN_FEATURES
    np.testing.assert_allclose(f["k_lag0"], 0.5, atol=1e-6)
    np.testing.assert_allclose(smart_persistence(f), 0.5 * f["pv_clear_target"], rtol=1e-6)


def test_scores_and_day_kinds():
    days = np.repeat(["a", "b"], 50)
    k = np.r_[np.ones(50), np.tile([0.2, 1.0], 25)]
    kinds = day_kinds(days, k)
    assert kinds["a"] == "sunny" and kinds["b"] == "cloudy"
    truth = np.arange(100.0)
    table = score({"smart persistence": truth + 2, "good": truth + 1}, truth, kinds.reindex(days).to_numpy())
    row = table.set_index("method").loc["good"]
    assert row["RMSE all days"] == 1 and row["skill all days"] == 0.5 and row["skill cloudy days"] == 0.5
