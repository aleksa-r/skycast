# ☀️ skycast: 15-minute solar power forecasts from sky images and weather forecasts

[![CI](https://github.com/aleksa-r/skycast/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksa-r/skycast/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://skycast-solar.streamlit.app)

**How much power will a solar array make in 15 minutes?** On a clear day, very little
changes. When clouds drift over, output can halve within a minute, and grid operators,
batteries and home energy systems need to know before it happens. `skycast` forecasts a
30-kW rooftop array by **looking at the sky** with a fish-eye camera and combining the images
with **NOAA's GFS weather forecast** and the last few minutes of power. It compares the
result with the standard baselines on held-out days. The networks ship as ONNX files
(2.4 MB), so forecasting needs neither PyTorch nor a GPU. A web app lets anyone explore
the forecasts.

**▶ Try it online, no installation: [skycast-solar.streamlit.app](https://skycast-solar.streamlit.app)**

![Web app](docs/app_screenshot.png)

## Quick start

```bash
git clone https://github.com/aleksa-r/skycast.git
cd skycast
pip install -e ".[app]"              # or: conda env create -f environment.yml
streamlit run app/streamlit_app.py   # web app
skycast demo                         # scores on the four bundled test days
python examples/demo.py              # same, plus a plot -> demo_output/
```

### Python

```python
from skycast.data import load_example
from skycast.forecast import Forecaster

forecaster = Forecaster()
fc = forecaster.forecast_day(load_example(), "2017-09-20")   # one forecast every 5 minutes
print(fc[["target_time", "actual", "smart persistence", "Sky camera + weather + history"]])

# your own inputs: power (kW) at t-10, t-5 and t minutes, three 64x64 sky images, optional GFS table
features = forecaster.features(issue_times, {10: p10, 5: p5, 0: p0}, gfs_table)
forecaster.predict(features, frames)    # frames: (n, 3, 64, 64, 3) uint8
```

## How it works

1. **Clear-sky index.** First the model needs to know what the array *would* produce under a
   cloudless sky at any moment. It learns this from the data: for every day of the year and
   every 5-minute slot, it takes a high quantile of the power measured within ±15 days over
   the training years, then smooths it. This captures the array's real tilt, shading and
   inverter limits without any panel specifications. Measured power divided by this
   clear-sky power is the clear-sky index *k* (1 = full sun). Every model forecasts *k*,
   so the predictable daily arc of the sun is taken care of.
2. **Inputs known at issue time *t*.**
   - *k* at *t*−10, *t*−5 and *t* minutes;
   - the sun's position at *t*+15, from the NOAA solar-position equations, checked against
     pvlib to 0.01°;
   - the latest GFS run issued before *t*, interpolated to *t*+15: cloud cover, downward
     shortwave radiation, precipitable water, humidity, temperature, precipitation and wind;
   - three sky images, 10, 5 and 0 minutes old, stacked so that cloud motion is visible.
3. **Models.**
   - *Weather + history*: a small multilayer perceptron on the tabular inputs (plus a
     gradient-boosting version of the same).
   - *Sky camera only*: a SUNSET-style CNN (Sun et al., 2019) on the three images.
   - *Sky camera + weather + history*: the CNN with a second branch for the tabular inputs,
     fused before the output.

   All are trained on the squared error in kW, so the effort goes where errors are large:
   midday on cloudy days. The last 10% of training days pick the best epoch.

## Benchmark: the 20 official SKIPP'D test days

There are 12,389 forecasts, issued every minute on 10 sunny and 10 cloudy days that were never
used for training. *Skill* = 1 − RMSE / RMSE(smart persistence), the standard measure in
solar forecasting. Smart persistence assumes the clear-sky index stays as it is now.

| method | RMSE all days (kW) | skill all | RMSE cloudy days | skill cloudy | RMSE sunny days | skill sunny |
|---|---:|---:|---:|---:|---:|---:|
| persistence | 3.68 | −4% | 5.14 | −1% | 1.10 | −281% |
| smart persistence | 3.55 | 0% | 5.07 | 0% | **0.29** | 0% |
| gradient boosting: weather + history | 3.11 | 12% | 4.44 | 12% | 0.26 | 9% |
| neural net: weather + history | 3.04 | 14% | 4.32 | 15% | 0.49 | −70% |
| CNN: sky images only | 2.92 | 18% | 4.14 | 18% | 0.55 | −90% |
| **CNN: sky images + weather + history** | **2.88** | **19%** | **4.09** | **19%** | 0.46 | −57% |

What the numbers say:

- **The sky camera helps.** Images alone cut the error by 18% against smart persistence, and
  combined with the weather forecast and power history by 19%. Weather and history without
  images reach 12–14%.
- **The gain is on cloudy days, where it matters.** That is where 15-minute errors are
  measured in kilowatts.
- **On sunny days the networks are worse than smart persistence.** The baseline is nearly
  perfect there (0.29 kW RMSE), and the networks' small biases of about 0.5 kW show up as
  large negative skill. Gradient boosting is the only learned model that stays ahead on
  sunny days. A practical system would fall back to smart persistence when the sky is clear.
- **No method predicts the exact minute a cloud edge arrives.** All learned forecasts hedge
  towards the middle on broken-cloud days, as in the plot below. This is the known limit of
  minimum-error forecasting from 64 × 64 images; probabilistic forecasts are the usual
  remedy.

![Cloudy test day](docs/cloudy_day.png)

Reproduce everything, including the bundled models: `python examples/train_and_benchmark.py`.
It needs PyTorch and downloads 2.4 GB; it takes about an hour on a laptop CPU.

## Data

[**SKIPP'D**](https://huggingface.co/datasets/solarbench/SKIPPD) (SKy Images and Photovoltaic
Power Generation Dataset, CC BY 4.0) from Stanford University:

- one 64 × 64 fish-eye sky image and one PV power reading per minute, from March 2017 to
  October 2019, 363,375 pairs in total;
- NOAA GFS forecasts for the site, as released on Hugging Face.

The bundle ships four of the test days (two sunny, two cloudy): power every minute, sky
images every 5 minutes and the GFS runs that cover them (4.7 MB). The app and tests
therefore work offline. `skycast prepare` downloads and decodes the full dataset.

Citation: Y. Nie, X. Li, A. Scott, Y. Sun, V. Venugopal, A. Brandt, *SKIPP'D: A SKy Images
and Photovoltaic Power Generation Dataset for short-term solar forecasting*, Solar Energy
255, 2023.

## Project layout

```
src/skycast/
  solar.py       sun position (NOAA equations), empirical clear-sky power, clear-sky index
  data.py        SKIPP'D download and decoding, forecast cases, GFS alignment, bundled days
  features.py    power-history, sun and weather predictors; smart persistence
  model.py       tabular network and sky-image CNN with optional fusion branch (PyTorch)
  train.py       training loop (memory-mapped images), ONNX export
  forecast.py    ONNX Runtime forecaster for new data and the bundled days
  evaluate.py    RMSE, MAE, forecast skill, sunny/cloudy split
  cli.py         command-line interface
app/             Streamlit web app
examples/        demo, training + benchmark, rebuilding the bundled days
tests/           pytest suite, including a headless run of the app
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest -q
```

## References

- Y. Sun, V. Venugopal, A. R. Brandt. *Short-term solar power forecast with deep learning:
  exploring optimal input and output configuration.* Solar Energy 188, 2019 (SUNSET).
- Y. Nie et al. *SKIPP'D: a SKy Images and Photovoltaic Power Generation Dataset for
  short-term solar forecasting.* Solar Energy 255, 2023.
- R. Marquez, C. F. M. Coimbra. *Proposed metric for evaluation of solar forecasting models.*
  Journal of Solar Energy Engineering 135, 2013 (forecast skill).

## License

MIT © Aleksa Radosavčević. The data are CC BY 4.0 (see *Data*).
