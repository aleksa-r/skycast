"""Forecast the four bundled test days and plot one cloudy day (no PyTorch, no download).

Run:  python examples/demo.py      (writes demo_output/cloudy_day.png)
"""

from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from skycast.data import load_example  # noqa: E402
from skycast.forecast import MODEL_LABELS, Forecaster  # noqa: E402

example = load_example()
forecaster = Forecaster()
methods = ["persistence", "smart persistence", *MODEL_LABELS.values()]

for day, kind in example.power.groupby("day")["kind"].first().items():
    fc = forecaster.forecast_day(example, day)
    rmse = {m: np.sqrt(np.mean((fc[m] - fc["actual"]) ** 2)) for m in methods}
    ref = rmse["smart persistence"]
    print(f"\n{day} ({kind}): RMSE in kW, skill vs smart persistence")
    for m in methods:
        print(f"  {m:36s} {rmse[m]:5.2f}  {1 - rmse[m] / ref:+.0%}")

fc = forecaster.forecast_day(example, "2017-09-20")
fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
ax.plot(fc["target_time"], fc["actual"], color="black", lw=1.5, label="actual")
ax.plot(fc["target_time"], fc["smart persistence"], color="grey", lw=1, ls="--", label="smart persistence")
ax.plot(fc["target_time"], fc[MODEL_LABELS["fusion"]], color="#d62728", lw=1.3, label=MODEL_LABELS["fusion"])
ax.plot(fc["target_time"], fc["clear sky"], color="#f2b134", lw=1, label="clear-sky power")
ax.set_ylabel("power (kW)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M", tz=fc["target_time"].dt.tz))
ax.set_title("15-minute-ahead forecasts on a cloudy test day (20 Sep 2017)")
ax.legend(frameon=False, ncol=4, fontsize=9)
out = Path("demo_output")
out.mkdir(exist_ok=True)
fig.savefig(out / "cloudy_day.png", dpi=110)
print(f"\nfigure -> {out / 'cloudy_day.png'}")
