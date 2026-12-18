"""The metric plugin interface.

A metric is a small class with a ``compute(ctx)`` method that returns a :class:`MetricResult`. Scores follow one
convention so a report reads at a glance: **higher is better, 0 to 1**. Details (per-column scores, raw numbers,
intervals) go in ``details``.

    from syntheval import Metric, register_metric, MetricResult

    @register_metric("row_count_ratio")
    class RowCountRatio(Metric):
        pillar = "fidelity"
        def compute(self, ctx):
            return self.result(min(len(ctx.synth), len(ctx.train)) / max(len(ctx.synth), len(ctx.train)))
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ..metadata import Metadata
from ..privacy import PrivacySpec

PILLARS = ("fidelity", "utility", "privacy", "rare")


@dataclass
class EvalContext:
    train: pd.DataFrame          # real rows the generator saw
    holdout: pd.DataFrame        # real rows it never saw
    synth: pd.DataFrame          # what it produced
    meta: Metadata
    seed: int = 0
    max_rows: int = 4000         # distance-based metrics subsample to this many rows
    privacy: PrivacySpec = field(default_factory=PrivacySpec)
    generator: str = ""
    achieved_epsilon: float | None = None
    is_reference: bool = False   # True when "synth" is really a slice of the real holdout
    cache: dict[str, Any] = field(default_factory=dict)

    def rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed + salt)

    def sample(self, df: pd.DataFrame, n: int, salt: int = 0) -> pd.DataFrame:
        if len(df) <= n:
            return df
        return df.iloc[self.rng(salt).choice(len(df), n, replace=False)]

    def restrict(self, mask_train, mask_holdout, mask_synth) -> "EvalContext":
        return EvalContext(
            train=self.train[mask_train].reset_index(drop=True),
            holdout=self.holdout[mask_holdout].reset_index(drop=True),
            synth=self.synth[mask_synth].reset_index(drop=True),
            meta=self.meta, seed=self.seed, max_rows=self.max_rows, privacy=self.privacy,
            generator=self.generator, achieved_epsilon=self.achieved_epsilon, is_reference=self.is_reference,
        )


@dataclass
class MetricResult:
    name: str
    pillar: str
    value: float | None                    # None = not applicable (e.g. no missing values, no target)
    details: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    scope: str = "overall"                 # "overall" or the slice name

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "pillar": self.pillar, "scope": self.scope,
                "value": None if self.value is None or not np.isfinite(self.value) else float(self.value),
                "note": self.note, "details": _jsonable(self.details)}


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


class Metric(ABC):
    name: ClassVar[str] = ""
    pillar: ClassVar[str] = "fidelity"
    #: pipeline stage that runs it: 4 = benchmark, 5 = rare-slice, 6 = classifier and report
    stage: ClassVar[int] = 4
    description: ClassVar[str] = ""

    def __init__(self, **params):
        self.params = params

    def result(self, value: float | None, details: dict | None = None, note: str = "") -> MetricResult:
        v = None if value is None or not np.isfinite(value) else float(np.clip(value, 0.0, 1.0))
        return MetricResult(self.name, self.pillar, v, details or {}, note)

    @abstractmethod
    def compute(self, ctx: EvalContext) -> MetricResult | list[MetricResult]: ...
