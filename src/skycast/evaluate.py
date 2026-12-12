"""Forecast scores as used in the solar-forecasting literature.

* **RMSE / MAE** in kW.
* **Forecast skill** = 1 - RMSE(model) / RMSE(smart persistence). Smart persistence assumes
  the clear-sky index stays as it is now; it is hard to beat on sunny days and is the standard
  yardstick. A skill of 0.2 means a 20% lower RMSE than that baseline.

The SKIPP'D test set has ten sunny and ten cloudy days; scores are given for both, since a
method can look excellent on sunny days simply because nothing happens.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def day_kinds(days: np.ndarray, k_now: np.ndarray) -> pd.Series:
    """Label each day ``sunny`` or ``cloudy`` by the variability of its clear-sky index.

    The more variable half of the days is called cloudy (on the SKIPP'D test set this gives
    the ten-and-ten split described by the dataset's authors).
    """
    k = pd.Series(np.asarray(k_now, float))
    variability = k.diff().abs().groupby(np.asarray(days)).mean()
    cut = variability.median()
    return pd.Series(np.where(variability > cut, "cloudy", "sunny"), index=variability.index, name="kind")


def score(predictions: Mapping[str, np.ndarray], truth: np.ndarray, case_kind: np.ndarray | None = None,
          reference: str = "smart persistence") -> pd.DataFrame:
    """RMSE, MAE and forecast skill per method: over all cases and, given ``case_kind``
    (``"sunny"``/``"cloudy"`` per case), on sunny and cloudy days separately."""
    truth = np.asarray(truth, float)
    groups = {"all days": np.ones(len(truth), bool)}
    if case_kind is not None:
        case_kind = np.asarray(case_kind)
        groups["sunny days"] = case_kind == "sunny"
        groups["cloudy days"] = case_kind == "cloudy"
    rows = []
    for name, pred in predictions.items():
        pred = np.asarray(pred, float)
        row = {"method": name}
        for g, mask in groups.items():
            err = pred[mask] - truth[mask]
            row[f"RMSE {g}"] = float(np.sqrt(np.mean(err**2)))
            row[f"MAE {g}"] = float(np.mean(np.abs(err)))
        rows.append(row)
    table = pd.DataFrame(rows)
    ref = table.set_index("method").loc[reference]
    for g in groups:
        table[f"skill {g}"] = 1 - table[f"RMSE {g}"] / ref[f"RMSE {g}"]
    order = ["method"] + [c for g in groups for c in (f"RMSE {g}", f"MAE {g}", f"skill {g}")]
    return table[order].round(3)
