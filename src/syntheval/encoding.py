"""Shared encoders so every metric looks at the data the same way."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metadata import Metadata

MISSING_TOKEN = "__missing__"


class TreeEncoder:
    """Numeric columns stay numeric (NaN allowed); categoricals become integer codes.

    Unseen categories map to -1. Fit on real training data, apply to anything.
    """

    def __init__(self, meta: Metadata, exclude: list[str] | None = None):
        self.meta = meta
        self.exclude = set(exclude or [])

    def fit(self, df: pd.DataFrame) -> "TreeEncoder":
        self.num = [c for c in self.meta.numeric if c not in self.exclude]
        self.cat = [c for c in self.meta.categorical if c not in self.exclude]
        self.maps = {
            c: {v: i for i, v in enumerate(pd.unique(df[c].astype(object).where(df[c].notna(), MISSING_TOKEN)))}
            for c in self.cat
        }
        self.columns = self.num + self.cat
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.num:
            cols.append(df[c].to_numpy(dtype=float))
        for c in self.cat:
            s = df[c].astype(object).where(df[c].notna(), MISSING_TOKEN)
            cols.append(s.map(self.maps[c]).fillna(-1).to_numpy(dtype=float))
        return np.column_stack(cols) if cols else np.zeros((len(df), 0))

    @property
    def categorical_mask(self) -> list[bool]:
        return [False] * len(self.num) + [True] * len(self.cat)


class DenseEncoder:
    """Standardised numerics + one-hot categoricals + missing indicators. For distances and density."""

    def __init__(self, meta: Metadata, max_levels: int = 30):
        self.meta = meta
        self.max_levels = max_levels

    def fit(self, df: pd.DataFrame) -> "DenseEncoder":
        self.stats: dict[str, tuple[float, float, float]] = {}
        for c in self.meta.numeric:
            x = df[c].to_numpy(dtype=float)
            med = np.nanmedian(x) if np.isfinite(x).any() else 0.0
            sd = np.nanstd(x)
            self.stats[c] = (med, sd if sd > 0 else 1.0, float(np.isnan(x).mean()))
        self.levels: dict[str, list] = {}
        for c in self.meta.categorical:
            vc = df[c].astype(object).where(df[c].notna(), MISSING_TOKEN).value_counts()
            self.levels[c] = list(vc.index[: self.max_levels])
        self.has_missing = [c for c, (_, _, r) in self.stats.items() if r > 0]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks = []
        for c in self.meta.numeric:
            med, sd, _ = self.stats[c]
            x = df[c].to_numpy(dtype=float)
            nan = np.isnan(x)
            blocks.append(((np.where(nan, med, x) - med) / sd)[:, None])
            if c in self.has_missing:
                blocks.append(nan.astype(float)[:, None])
        for c in self.meta.categorical:
            s = df[c].astype(object).where(df[c].notna(), MISSING_TOKEN)
            blocks.append(np.column_stack([(s == lv).to_numpy(dtype=float) for lv in self.levels[c]]))
        return np.hstack(blocks) if blocks else np.zeros((len(df), 0))


# ---- missing-value handling for generators that cannot model NaN -------------------------

def add_missing_indicators(df: pd.DataFrame, meta: Metadata) -> tuple[pd.DataFrame, dict]:
    """Replace NaN in numeric columns by the median and add a ``<col>__isna`` categorical column."""
    out = df.copy()
    info: dict[str, float] = {}
    for c in meta.numeric:
        isna = out[c].isna()
        if isna.any():
            info[c] = float(out[c].median())
            out[c] = out[c].fillna(info[c])
            out[c + "__isna"] = np.where(isna, "1", "0")
    return out, info


def restore_missing(df: pd.DataFrame, info: dict) -> pd.DataFrame:
    out = df.copy()
    for c in info:
        flag = c + "__isna"
        if flag in out:
            out.loc[out[flag].astype(str) == "1", c] = np.nan
            out = out.drop(columns=[flag])
    return out


def match_dtypes(synth: pd.DataFrame, real: pd.DataFrame, meta: Metadata) -> pd.DataFrame:
    """Make a synthetic frame look like the real one: column order, integer columns, category types."""
    out = synth[list(meta.columns)].copy()
    for c in meta.numeric:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if pd.api.types.is_integer_dtype(real[c]) and not out[c].isna().any():
            out[c] = np.round(out[c]).astype(real[c].dtype)
    for c in meta.categorical:
        try:
            if pd.api.types.is_numeric_dtype(real[c]) and not pd.api.types.is_bool_dtype(real[c]):
                out[c] = pd.to_numeric(out[c], errors="coerce").astype(real[c].dtype)
            elif pd.api.types.is_bool_dtype(real[c]):
                out[c] = out[c].astype(str).str.lower().isin(["true", "1"])
            else:
                out[c] = out[c].astype(real[c].dtype if real[c].dtype != object else object)
        except (ValueError, TypeError):
            pass
    return out.reset_index(drop=True)
