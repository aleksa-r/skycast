import numpy as np
import pandas as pd
import pytest

from skycast.solar import ClearSky, clear_sky_index, local_standard_time, solar_position


def test_solar_noon_and_night():
    t = pd.to_datetime(["2018-06-21 12:10", "2018-06-21 00:00"]).tz_localize("Etc/GMT+8")
    pos = solar_position(t)
    # summer solstice at 37.4 N: noon zenith ~ 37.4 - 23.44 = 14 deg, sun due south
    assert pos["zenith"].iloc[0] == pytest.approx(14.0, abs=0.6)
    assert pos["azimuth"].iloc[0] == pytest.approx(180, abs=8)
    assert pos["zenith"].iloc[1] > 90


def test_local_standard_time_ignores_dst():
    t = pd.to_datetime(["2018-07-01 12:00"]).tz_localize("US/Pacific")
    assert local_standard_time(t)[0].hour == 11
    with pytest.raises(ValueError):
        local_standard_time(pd.to_datetime(["2018-07-01"]))


def test_clear_sky_fit_recovers_envelope():
    times = pd.date_range("2018-01-01", "2018-12-31", freq="10min", tz="Etc/GMT+8")
    times = times[(times.hour >= 6) & (times.hour < 18)]
    shape = np.clip(np.sin(np.pi * (times.hour + times.minute / 60 - 6) / 12), 0, None) * 25
    rng = np.random.default_rng(0)
    clouds = np.where(rng.random(len(times)) < 0.3, rng.uniform(0.1, 0.8, len(times)), 1.0)
    cs = ClearSky.fit(times, shape * clouds)
    noon = pd.to_datetime(["2018-05-01 12:00"]).tz_localize("Etc/GMT+8")
    assert cs(noon)[0] == pytest.approx(25, rel=0.08)


def test_bundled_clear_sky_and_index():
    cs = ClearSky.bundled()
    t = pd.to_datetime(["2018-06-21 12:00", "2018-06-21 23:00"]).tz_localize("US/Pacific")
    v = cs(t)
    assert 18 < v[0] < 32 and v[1] < 0.5
    assert clear_sky_index([10, 5], [20, 0.1]).tolist() == [0.5, 1.6]
