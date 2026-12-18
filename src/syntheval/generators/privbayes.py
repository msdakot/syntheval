"""PrivBayes (Zhang et al., SIGMOD 2014): a differentially private Bayesian network.

1. Discretise numeric columns into equal-width bins over *public* bounds.
2. Learn a degree-``k`` Bayesian network with the exponential mechanism (score: total variation
   between the joint and the product of marginals, sensitivity 3/n in the original paper).
3. Release each node's conditional table with Laplace noise.
4. Sample rows by walking the network.

The budget splits ``beta`` / ``1 - beta`` between structure and tables. With ``epsilon=None`` the same
code runs with no noise (a plain discrete Bayesian network), which is the non-private reference.

Honest caveats: pass public ``bounds`` in the metadata, otherwise the bin edges are taken from the data and
that step is not covered by the guarantee. This is a compact re-implementation for benchmarking, not an audited
privacy library.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator

_MISSING = "__missing__"


@register_generator("privbayes")
class PrivBayes(Generator):
    supports_dp = True
    description = "Differentially private Bayesian network (PrivBayes). Works at any epsilon, CPU only."

    def __init__(self, seed: int = 0, degree: int = 2, bins: int = 12, beta: float = 0.3, **params):
        super().__init__(seed, degree=degree, bins=bins, beta=beta, **params)
        self.degree, self.bins, self.beta = degree, bins, beta

    # ---- discretisation ----------------------------------------------------
    def _discretise(self, df: pd.DataFrame, meta: Metadata) -> np.ndarray:
        cols = []
        for c in meta.names:
            if c in self._edges:
                x = df[c].to_numpy(dtype=float)
                code = np.clip(np.digitize(x, self._edges[c][1:-1]), 0, len(self._edges[c]) - 2)
                code = np.where(np.isnan(x), self._card[c] - 1, code)   # last slot = missing
            else:
                s = df[c].astype(object).where(df[c].notna(), _MISSING)
                code = s.map(self._cat_index[c]).fillna(0).to_numpy(dtype=int)
            cols.append(code.astype(int))
        return np.column_stack(cols)

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        rng = np.random.default_rng(self.seed)
        self._names = meta.names
        n, d = len(df), len(self._names)
        self._edges, self._card, self._cat_index, self._cat_levels = {}, {}, {}, {}
        self._int = {c: pd.api.types.is_integer_dtype(df[c]) for c in meta.numeric}
        for c in meta.numeric:
            lo, hi = meta.bounds.get(c, (float(df[c].min()), float(df[c].max())))
            hi = hi if hi > lo else lo + 1.0
            self._edges[c] = np.linspace(lo, hi, self.bins + 1)
            self._card[c] = self.bins + (1 if df[c].isna().any() else 0)   # extra slot = missing
        for c in meta.categorical:
            s = df[c].astype(object).where(df[c].notna(), _MISSING)
            levels = list(pd.unique(s))
            self._cat_levels[c] = levels
            self._cat_index[c] = {v: i for i, v in enumerate(levels)}
            self._card[c] = len(levels)
        # numeric columns with missing values keep their "missing" slot as the last code
        X = self._discretise(df, meta)
        eps = privacy.epsilon if privacy.is_private else None
        eps1 = (eps * self.beta) if eps else None
        eps2 = (eps * (1 - self.beta)) if eps else None

        # ---- structure: greedy network ----------------------------------------------------------
        k = min(self.degree, d - 1)
        first = int(rng.integers(d))
        order, parents = [first], {first: []}
        remaining = [j for j in range(d) if j != first]
        card = [self._card[c] for c in self._names]
        while remaining:
            cands = []
            for j in remaining:
                pool = order
                size = min(k, len(pool))
                if size == 0:
                    cands.append((j, ()))
                    continue
                # a bounded sample of parent sets keeps this tractable for wide tables
                sets = {tuple(sorted(rng.choice(pool, size=size, replace=False))) for _ in range(min(6, math.comb(len(pool), size)))}
                cands.extend((j, s) for s in sets)
            scores = np.array([self._tv_score(X, j, s, card) for j, s in cands])
            if eps1 is None:
                pick = int(np.argmax(scores))
            else:
                per_step = eps1 / max(d - 1, 1)
                logits = per_step * scores * n / (2 * 3.0)         # exp. mechanism, sensitivity 3/n
                logits -= logits.max()
                p = np.exp(logits)
                p /= p.sum()
                pick = int(rng.choice(len(cands), p=p))
            j, s = cands[pick]
            order.append(j)
            parents[j] = list(s)
            remaining.remove(j)
        self._order, self._parents = order, parents

        # ---- parameters: noisy conditional tables --------------------------------------------------
        self._tables: dict[int, np.ndarray] = {}
        for j in order:
            ps = parents[j]
            dims = [card[p] for p in ps] + [card[j]]
            counts = np.zeros(dims)
            np.add.at(counts, tuple(X[:, p] for p in ps) + (X[:, j],), 1.0)
            if eps2 is not None:
                counts = counts + rng.laplace(0.0, 2.0 * d / eps2, size=counts.shape)
            counts = np.clip(counts, 0, None) + 1e-9
            self._tables[j] = counts / counts.sum(axis=-1, keepdims=True)

    @staticmethod
    def _tv_score(X: np.ndarray, j: int, parents: tuple, card: list[int]) -> float:
        if not parents:
            return 0.0
        n = len(X)
        pidx = np.zeros(n, dtype=np.int64)
        for p in parents:
            pidx = pidx * card[p] + X[:, p]
        pcard = int(np.prod([card[p] for p in parents]))
        joint = np.zeros((pcard, card[j]))
        np.add.at(joint, (pidx, X[:, j]), 1.0)
        joint /= n
        prod = np.outer(joint.sum(1), joint.sum(0))
        return float(0.5 * np.abs(joint - prod).sum())              # dependence between child and parents

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        d = len(self._names)
        X = np.zeros((n, d), dtype=int)
        for j in self._order:
            ps = self._parents[j]
            table = self._tables[j]
            if not ps:
                X[:, j] = rng.choice(table.shape[-1], size=n, p=table)
                continue
            idx = tuple(X[:, p] for p in ps)
            probs = table[idx]                                           # (n, card_j)
            cum = probs.cumsum(1)
            r = rng.random((n, 1))
            X[:, j] = np.minimum((r > cum).sum(1), table.shape[-1] - 1)
        out: dict[str, np.ndarray] = {}
        for j, c in enumerate(self._names):
            if c in self._edges:
                e = self._edges[c]
                code = X[:, j]
                miss = code >= len(e) - 1
                code = np.minimum(code, len(e) - 2)
                x = e[code] + rng.random(n) * (e[code + 1] - e[code])
                x[miss] = np.nan
                out[c] = x
            else:
                levels = np.asarray(self._cat_levels[c], dtype=object)
                v = levels[X[:, j]]
                out[c] = np.where(v == _MISSING, None, v)
        return pd.DataFrame(out)
