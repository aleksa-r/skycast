"""SkyCast web app - run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skycast.data import load_example  # noqa: E402
from skycast.forecast import MODEL_LABELS, Forecaster  # noqa: E402

st.set_page_config(page_title="SkyCast", page_icon="☀️", layout="wide")
st.title("☀️ SkyCast")
st.write(
    "**How much power will the solar panels make in 15 minutes?** On a sunny day that is easy. "
    "When clouds drift over, output can halve within a minute. SkyCast forecasts a 30-kW rooftop "
    "array at Stanford University by *looking at the sky* with a fish-eye camera and combining that "
    "with NOAA's weather forecast and the last few minutes of power. Pick one of four held-out test "
    "days - none of them was used in training - and compare the methods."
)


@st.cache_resource(show_spinner=False)
def _forecaster() -> Forecaster:
    return Forecaster()


@st.cache_data(show_spinner=False)
def _example():
    return load_example()


@st.cache_data(show_spinner=False)
def _day(day: str) -> pd.DataFrame:
    return _forecaster().forecast_day(_example(), day)


example = _example()
days = example.power.groupby("day")["kind"].first()
labels = {d: f"{pd.Timestamp(d):%d %B %Y} - {k}" for d, k in days.items()}

with st.sidebar:
    st.header("Day")
    day = st.radio("Test day", list(days.index), format_func=labels.get,
                   index=list(days.index).index("2017-09-20") if "2017-09-20" in days.index else 0)
    methods_all = ["smart persistence", *[MODEL_LABELS[k] for k in ("tabular", "sky", "fusion")]]
    shown = st.multiselect("Methods to show", ["persistence", *methods_all],
                           default=["smart persistence", MODEL_LABELS["fusion"]])
    st.caption("Data: SKIPP'D (Stanford University, CC BY 4.0) with NOAA GFS forecasts.")

fc = _day(day)
tab_day, tab_sky, tab_about = st.tabs(["Forecasts through the day", "What the camera sees", "How it works"])

with tab_day:
    plot = fc.assign(hour=fc["target_time"].dt.hour + fc["target_time"].dt.minute / 60,
                     clock=fc["target_time"].dt.strftime("%H:%M"))
    long = plot.melt(id_vars=["hour", "clock"], value_vars=["actual", *shown], var_name="series", value_name="kW")
    colors = alt.Scale(domain=["actual", "persistence", *methods_all],
                       range=["#222222", "#bbbbbb", "#9e9e9e", "#1f77b4", "#ff7f0e", "#d62728"])
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=1.6)
        .encode(
            x=alt.X("hour:Q", title="time of day (Pacific)", scale=alt.Scale(zero=False),
                    axis=alt.Axis(labelExpr="datum.value + ':00'", tickMinStep=1)),
            y=alt.Y("kW:Q", title="power (kW)"),
            color=alt.Color("series:N", scale=colors, legend=alt.Legend(orient="bottom", columns=3, labelLimit=320)),
            strokeDash=alt.condition(alt.datum.series == "actual", alt.value([1, 0]), alt.value([4, 2])),
            tooltip=[alt.Tooltip("clock:N", title="time"), "series:N", alt.Tooltip("kW:Q", format=".1f")],
        )
        .properties(height=420)
        .interactive(bind_y=False)
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Each forecast is drawn at the time it is *for*, i.e. issued 15 minutes earlier.")
    rows = []
    ref = None
    for m in ["persistence", *methods_all]:
        err = fc[m] - fc["actual"]
        rmse = float(np.sqrt(np.mean(err**2)))
        if m == "smart persistence":
            ref = rmse
        rows.append({"method": m, "RMSE (kW)": rmse, "MAE (kW)": float(np.mean(np.abs(err)))})
    table = pd.DataFrame(rows)
    table["skill vs smart persistence"] = 1 - table["RMSE (kW)"] / ref
    st.dataframe(table.style.format({"RMSE (kW)": "{:.2f}", "MAE (kW)": "{:.2f}",
                                     "skill vs smart persistence": "{:+.0%}"}),
                 width="stretch", hide_index=True)
    st.caption("Skill = how much smaller the error is than *smart persistence* (\"the sky stays as it is now\"), "
               "the standard yardstick in solar forecasting. On a sunny day there is little to gain.")

with tab_sky:
    times = fc["issue_time"].dt.strftime("%H:%M").tolist()
    pick = st.select_slider("Forecast issued at", times, value=times[len(times) // 2])
    i = times.index(pick)
    t = fc["issue_time"].iloc[i].tz_convert("UTC")
    img_t = pd.DatetimeIndex(example.image_times).tz_convert("UTC")
    cols = st.columns(3)
    for col, lag in zip(cols, (10, 5, 0), strict=True):
        pos = np.flatnonzero(img_t == t - pd.Timedelta(minutes=lag))
        col.markdown(f"**{lag} min before**" if lag else "**now**")
        if len(pos):
            col.image(np.kron(example.images[pos[0]], np.ones((5, 5, 1), np.uint8)), width="stretch")
    row = fc.iloc[i]
    st.markdown(f"Forecast for **{row['target_time']:%H:%M}**, actual power then **{row['actual']:.1f} kW** "
                f"(clear-sky {row['clear sky']:.1f} kW):")
    st.dataframe(pd.DataFrame({"method": ["persistence", *methods_all],
                               "forecast (kW)": [row[m] for m in ["persistence", *methods_all]]})
                 .style.format({"forecast (kW)": "{:.1f}"}), hide_index=True)
    st.caption("The camera looks straight up through a fish-eye lens; the sun is the bright spot. "
               "Three frames five minutes apart show which way the clouds are moving.")

with tab_about:
    st.markdown((Path(__file__).parent / "about.md").read_text(encoding="utf-8"))
    bench = Path(__file__).resolve().parents[1] / "docs" / "benchmark.csv"
    if bench.exists():
        b = pd.read_csv(bench)
        cols = ["method", "RMSE all days", "skill all days", "RMSE sunny days", "skill sunny days",
                "RMSE cloudy days", "skill cloudy days"]
        st.dataframe(b[cols], width="stretch", hide_index=True)
