"""Training of the forecasting networks (needs PyTorch: ``pip install 'skycast[train]'``).

Every network predicts the clear-sky index ``k`` at ``t + 15 min``; the loss is the squared
error of the resulting *power* (``k * clear-sky power`` vs measured kW), so the networks
spend their effort where the errors in kilowatts are large - around midday on cloudy days.
The last 10% of training days are held out for choosing the best epoch; the official
SKIPP'D test days are never seen in training.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .data import FRAME_LAGS


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 6
    cases_per_epoch: int = 140_000  # random subset each epoch (consecutive minutes are near duplicates)
    batch: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    width: int = 24
    seed: int = 0


def split_validation(days: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    """Boolean mask of cases belonging to the last ``fraction`` of distinct days."""
    uniq = np.unique(days)
    cut = uniq[int(len(uniq) * (1 - fraction))]
    return days >= cut


def frames(images: np.ndarray, frame_rows: np.ndarray) -> np.ndarray:
    """Gather image stacks: ``frame_rows`` (n, n_frames) -> (n, 3 * n_frames, 64, 64) float32."""
    order = np.argsort(frame_rows, axis=None)  # sorted reads are faster on a memory map
    flat = np.empty((frame_rows.size, 64, 64, 3), np.uint8)
    flat[order] = images[frame_rows.ravel()[order]]
    x = flat.reshape(len(frame_rows), -1, 64, 64, 3).transpose(0, 1, 4, 2, 3)
    return x.reshape(len(frame_rows), -1, 64, 64).astype(np.float32)


def train(
    kind: str,
    y_power: np.ndarray,
    clear_sky_target: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    tabular: np.ndarray | None = None,
    images: np.ndarray | None = None,
    frame_rows: np.ndarray | None = None,
    config: TrainConfig | None = None,
    log: Callable[[str], None] = print,
):
    """Train ``kind`` = ``"tabular"``, ``"sky"`` (images only) or ``"fusion"`` (images + tabular).

    Returns the network with the best validation RMSE (kW), in eval mode.
    """
    import torch

    from .model import SkyNet, TabularNet

    cfg = config or TrainConfig()
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    use_img, use_tab = kind in ("sky", "fusion"), kind in ("tabular", "fusion")
    if use_tab:
        mean, std = tabular[train_mask].mean(0), tabular[train_mask].std(0) + 1e-6
    if kind == "tabular":
        net = TabularNet(tabular.shape[1], mean, std)
    else:
        net = SkyNet(len(FRAME_LAGS), tabular.shape[1] if use_tab else 0,
                     mean if use_tab else None, std if use_tab else None, width=cfg.width)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * (min(cfg.cases_per_epoch, int(train_mask.sum())) // cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps, pct_start=0.15)
    pcs = np.maximum(clear_sky_target, 1.0).astype(np.float32)
    y = y_power.astype(np.float32)
    train_idx, val_idx = np.flatnonzero(train_mask), np.flatnonzero(val_mask)

    def batch_inputs(idx):
        args = []
        if use_img:
            args.append(torch.from_numpy(frames(images, frame_rows[idx])))
        if use_tab:
            args.append(torch.from_numpy(tabular[idx].astype(np.float32)))
        return args

    def predict(idx) -> np.ndarray:
        net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), 1024):
                b = idx[s:s + 1024]
                out.append(net(*batch_inputs(b)).numpy() * pcs[b])
        net.train()
        return np.concatenate(out)

    best, best_state, t0 = np.inf, None, time.time()
    for epoch in range(cfg.epochs):
        chosen = rng.permutation(train_idx)[: cfg.cases_per_epoch]
        losses = []
        for s in range(0, len(chosen) - cfg.batch + 1, cfg.batch):
            b = chosen[s:s + cfg.batch]
            k_hat = net(*batch_inputs(b))
            loss = ((k_hat * torch.from_numpy(pcs[b]) - torch.from_numpy(y[b])) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        val_rmse = float(np.sqrt(np.mean((predict(val_idx) - y[val_idx]) ** 2)))
        log(f"{kind:8s} epoch {epoch + 1}/{cfg.epochs}  train RMSE {np.sqrt(np.mean(losses)):.3f} kW  "
            f"val RMSE {val_rmse:.3f} kW  ({(time.time() - t0) / 60:.1f} min)")
        if val_rmse < best:
            best, best_state = val_rmse, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    net.val_rmse = best  # type: ignore[attr-defined]
    net.predict_power = predict  # type: ignore[attr-defined]
    return net


def export(net, kind: str, path: str | Path, n_tabular: int, meta: dict | None = None) -> None:
    """Export to ONNX (inputs ``images`` and/or ``tabular``, output ``k``) plus a JSON sidecar."""
    import torch

    path = Path(path)
    batch = {0: "n"}
    args, names = [], []
    if kind in ("sky", "fusion"):
        args.append(torch.zeros(2, 3 * len(FRAME_LAGS), 64, 64))
        names.append("images")
    if kind in ("tabular", "fusion"):
        args.append(torch.zeros(2, n_tabular))
        names.append("tabular")
    torch.onnx.export(net, tuple(args), path, input_names=names, output_names=["k"],
                      dynamic_axes={**{n: batch for n in names}, "k": batch}, opset_version=17, dynamo=False)
    info = {"kind": kind, "inputs": names, "frame_lags_min": list(FRAME_LAGS), **(meta or {})}
    path.with_suffix(".json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


def config_dict(cfg: TrainConfig) -> dict:
    return asdict(cfg)
