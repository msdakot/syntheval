"""Tabular <-> tensor codec shared by the in-house neural generators (DP-SGD VAE, DP-GAN).

Numerics are clipped to public bounds and scaled to [-1, 1]. Categoricals are one-hot. A numeric column
with missing values gets a 0/1 indicator. Using fixed, public bounds (from the metadata) matters for
differential privacy: bounds taken from the data are themselves a leak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..metadata import Metadata

_MISSING = "__missing__"


class TabularCodec:
    def __init__(self, meta: Metadata, max_levels: int = 40):
        self.meta, self.max_levels = meta, max_levels

    def fit(self, df: pd.DataFrame) -> "TabularCodec":
        self.bounds, self.has_missing, self.levels = {}, {}, {}
        for c in self.meta.numeric:
            lo, hi = self.meta.bounds.get(c, (float(df[c].min()), float(df[c].max())))
            self.bounds[c] = (lo, hi if hi > lo else lo + 1.0)
            self.has_missing[c] = bool(df[c].isna().any())
        for c in self.meta.categorical:
            s = df[c].astype(object).where(df[c].notna(), _MISSING)
            self.levels[c] = list(s.value_counts().index[: self.max_levels])
        # layout of the encoded vector: (kind, column, start, width)
        self.layout, pos = [], 0
        for c in self.meta.numeric:
            self.layout.append(("num", c, pos, 1)); pos += 1
            if self.has_missing[c]:
                self.layout.append(("ind", c, pos, 1)); pos += 1
        for c in self.meta.categorical:
            w = len(self.levels[c])
            self.layout.append(("cat", c, pos, w)); pos += w
        self.dim = pos
        return self

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), self.dim), dtype=np.float32)
        for kind, c, a, w in self.layout:
            if kind == "num":
                lo, hi = self.bounds[c]
                x = df[c].to_numpy(dtype=float)
                x = np.where(np.isnan(x), (lo + hi) / 2, np.clip(x, lo, hi))
                out[:, a] = 2 * (x - lo) / (hi - lo) - 1
            elif kind == "ind":
                out[:, a] = df[c].isna().to_numpy(dtype=np.float32)
            else:
                s = df[c].astype(object).where(df[c].notna(), _MISSING)
                idx = s.map({v: i for i, v in enumerate(self.levels[c])})
                ok = idx.notna().to_numpy()
                out[np.flatnonzero(ok), a + idx[ok].to_numpy(dtype=int)] = 1.0
        return out

    def activate(self, raw):
        """Torch: turn raw network output into a valid encoded row (tanh / sigmoid / softmax blocks)."""
        import torch

        parts = []
        for kind, c, a, w in self.layout:
            block = raw[:, a:a + w]
            if kind == "num":
                parts.append(torch.tanh(block))
            elif kind == "ind":
                parts.append(torch.sigmoid(block))
            else:
                parts.append(torch.softmax(block, dim=1))
        return torch.cat(parts, dim=1)

    def decode(self, enc: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
        """Encoded probabilities -> dataframe. Categories are *sampled* from their softmax block."""
        out: dict[str, np.ndarray] = {}
        for kind, c, a, w in self.layout:
            block = enc[:, a:a + w]
            if kind == "num":
                lo, hi = self.bounds[c]
                out[c] = (np.clip(block[:, 0], -1, 1) + 1) / 2 * (hi - lo) + lo
            elif kind == "ind":
                miss = block[:, 0] > 0.5
                out[c] = np.where(miss, np.nan, out[c])
            else:
                p = np.clip(block, 1e-9, None)
                p = p / p.sum(1, keepdims=True)
                cum = p.cumsum(1)
                idx = np.minimum((rng.random((len(p), 1)) > cum).sum(1), w - 1)
                lv = np.asarray(self.levels[c], dtype=object)[idx]
                out[c] = np.where(lv == _MISSING, None, lv)
        return pd.DataFrame(out)[self.meta.names]
