"""Gaussian copula: marginals as empirical distributions, dependence as one correlation matrix.

Implemented from scratch (numpy/scipy only) so it works anywhere. Missing numeric values are modelled
by a hidden indicator column, so missingness that depends on other columns survives sampling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..encoding import add_missing_indicators, restore_missing
from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator


@register_generator("gaussian_copula")
class GaussianCopula(Generator):
    description = "Empirical marginals joined by a Gaussian copula. Fast, no GPU, no extra dependencies."

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        work, self._miss = add_missing_indicators(df, meta)
        self._num = [c for c in meta.numeric]
        self._cat = [c for c in meta.categorical] + [c for c in work.columns if c.endswith("__isna")]
        self._order = self._num + self._cat
        z = np.empty((len(work), len(self._order)))
        self._num_sorted: dict[str, np.ndarray] = {}
        self._cat_levels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        rng = np.random.default_rng(self.seed)
        n = len(work)
        for j, c in enumerate(self._order):
            s = work[c]
            if c in self._num:
                x = s.to_numpy(dtype=float)
                self._num_sorted[c] = np.sort(x)
                ranks = stats.rankdata(x, method="average")
                u = (ranks - 0.5) / n
            else:
                codes, uniques = pd.factorize(s.astype(object).where(s.notna(), "__missing__"))
                freq = np.bincount(codes, minlength=len(uniques)) / n
                upper = np.cumsum(freq)
                lower = upper - freq
                self._cat_levels[c] = (np.asarray(uniques, dtype=object), upper)
                u = lower[codes] + rng.random(n) * freq[codes]      # dequantise inside the category's interval
            z[:, j] = stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
        corr = np.corrcoef(z, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        # make it positive definite
        w, v = np.linalg.eigh(corr)
        corr = (v * np.clip(w, 1e-6, None)) @ v.T
        d = np.sqrt(np.diag(corr))
        self._corr = corr / np.outer(d, d)
        self._chol = np.linalg.cholesky(self._corr)

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, len(self._order))) @ self._chol.T
        u = stats.norm.cdf(z)
        data: dict[str, np.ndarray] = {}
        for j, c in enumerate(self._order):
            if c in self._num:
                data[c] = np.quantile(self._num_sorted[c], u[:, j])
            else:
                levels, upper = self._cat_levels[c]
                idx = np.minimum(np.searchsorted(upper, u[:, j], side="right"), len(levels) - 1)
                data[c] = levels[idx]
        out = pd.DataFrame(data)
        return restore_missing(out, self._miss).replace("__missing__", np.nan)
