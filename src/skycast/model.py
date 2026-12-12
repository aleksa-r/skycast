"""Forecasting networks (PyTorch). All predict the clear-sky index at ``t + 15 min``.

* :class:`TabularNet` - weather forecast + power history + sun position (no images).
* :class:`SkyNet` - a small CNN on three sky images (``t - 10``, ``t - 5`` and ``t`` minutes,
  stacked as 9 channels so that cloud motion is visible), optionally fused with the tabular
  inputs. With ``n_tabular=0`` it sees images only.

The design follows SUNSET (Sun, Venugopal & Brandt, Solar Energy 2019), a compact CNN that
is hard to beat on this kind of data, with batch normalisation and a separate branch for
the tabular inputs. Inputs are standardised inside the network, so exported ONNX models take
raw values: images as uint8-range floats and tabular features in their natural units.
"""

from __future__ import annotations

import torch
from torch import nn


class TabularNet(nn.Module):
    def __init__(self, n_features: int, mean=None, std=None, hidden: int = 128):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer("std", torch.ones(n_features) if std is None else torch.as_tensor(std).float())
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, tabular: torch.Tensor) -> torch.Tensor:
        return self.net((tabular - self.mean) / self.std).squeeze(1)


def _conv(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SkyNet(nn.Module):
    """CNN over a stack of sky images, optionally fused with tabular features."""

    def __init__(self, n_frames: int = 3, n_tabular: int = 0, mean=None, std=None, width: int = 24):
        super().__init__()
        self.n_tabular = n_tabular
        self.cnn = nn.Sequential(
            _conv(3 * n_frames, width, stride=2),           # 32 x 32
            _conv(width, 2 * width), nn.MaxPool2d(2),        # 16 x 16
            _conv(2 * width, 2 * width), nn.MaxPool2d(2),    # 8 x 8
            _conv(2 * width, 4 * width), nn.MaxPool2d(2),    # 4 x 4: a coarse map of where the clouds are
            nn.Flatten(),
        )
        img_dim = 4 * width * 16
        self.img_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(img_dim, 128), nn.ReLU(inplace=True))
        if n_tabular:
            self.register_buffer("mean", torch.zeros(n_tabular) if mean is None else torch.as_tensor(mean).float())
            self.register_buffer("std", torch.ones(n_tabular) if std is None else torch.as_tensor(std).float())
            self.tab = nn.Sequential(nn.Linear(n_tabular, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(128 + (64 if n_tabular else 0), 64), nn.ReLU(inplace=True),
                                  nn.Linear(64, 1))

    def forward(self, images: torch.Tensor, tabular: torch.Tensor | None = None) -> torch.Tensor:
        """``images``: (n, 3 * frames, 64, 64) in 0..255; ``tabular``: (n, n_tabular)."""
        h = self.img_head(self.cnn(images / 255.0 - 0.5))
        if self.n_tabular:
            h = torch.cat([h, self.tab((tabular - self.mean) / self.std)], dim=1)
        return self.head(h).squeeze(1)
