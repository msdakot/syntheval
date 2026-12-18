"""The harness: stages 3 to 6 of the audit, run for every generator and every privacy setting."""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import metrics as _metrics_pkg  # noqa: F401  (registers built-ins)
from . import generators as _generators_pkg  # noqa: F401
from .data import Splits, load_table, make_splits
from .metadata import Metadata
from .metrics.base import EvalContext, MetricResult, PILLARS
from .privacy import PrivacySpec
from .registry import get_generator, get_metric, metrics as metric_registry


@dataclass
class GeneratorSpec:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    #: epsilons to sweep for generators that support differential privacy
    epsilons: list[float] = field(default_factory=list)
    #: also run once without a privacy guarantee (epsilon = infinity) when sweeping
    include_non_private: bool = True
    delta: float | None = None
    label: str | None = None

    def runs(self) -> list[tuple[PrivacySpec, str]]:
        cls = get_generator(self.name)
        base = self.label or self.name
        if not (cls.supports_dp and self.epsilons):
            return [(PrivacySpec(), base)]
        runs = [(PrivacySpec(e, self.delta), f"{base} (eps={e:g})") for e in self.epsilons]
        if self.include_non_private:
            runs.insert(0, (PrivacySpec(), f"{base} (eps=inf)"))
        return runs


@dataclass
class RunResult:
    label: str
    generator: str
    epsilon: float | None
    achieved_epsilon: float | None
    fit_seconds: float = 0.0
    n_synthetic: int = 0
    results: list[MetricResult] = field(default_factory=list)
    error: str | None = None
    is_reference: bool = False
    synthetic: pd.DataFrame | None = field(default=None, repr=False)

    def value(self, name: str) -> float | None:
        for r in self.results:
            if r.name == name:
                return r.value
        return None

    def pillar_scores(self) -> dict[str, float | None]:
        out = {}
        for p in PILLARS:
            v = [r.value for r in self.results if r.pillar == p and r.value is not None]
            out[p] = float(np.mean(v)) if v else None
        return out


@dataclass
class BenchmarkResult:
    runs: list[RunResult]
    meta: Metadata
    info: dict[str, Any] = field(default_factory=dict)

    def table(self, details: bool = False) -> pd.DataFrame:
        rows = []
        for run in self.runs:
            row = {"run": run.label, "epsilon": "inf" if run.epsilon is None else run.epsilon}
            for r in run.results:
                if r.value is not None:
                    row[r.name] = r.value
            rows.append(row)
        df = pd.DataFrame(rows).set_index("run")
        return df

    def summary(self) -> pd.DataFrame:
        rows = []
        for run in self.runs:
            ps = run.pillar_scores()
            rows.append({"run": run.label, **{k: v for k, v in ps.items()}})
        return pd.DataFrame(rows).set_index("run")

    # report writers live in report.py; thin wrappers keep the API in one place
    def to_markdown(self) -> str:
        from .report import to_markdown
        return to_markdown(self)

    def to_html(self) -> str:
        from .report import to_html
        return to_html(self)

    def to_dict(self) -> dict[str, Any]:
        from .report import to_dict
        return to_dict(self)

    def save(self, directory: str | Path, samples: bool = False) -> Path:
        from .report import save
        return save(self, directory, samples=samples)


class Benchmark:
    """Run generators against a real train / holdout split and score the results.

    >>> bench = Benchmark(train, holdout, meta, [GeneratorSpec("gaussian_copula")])
    >>> result = bench.run()
    """

    def __init__(self, train: pd.DataFrame, holdout: pd.DataFrame, meta: Metadata,
                 generators: list[GeneratorSpec | str | dict], metrics: list[str] | None = None,
                 seed: int = 0, n_synthetic: int | None = None, max_rows: int = 4000,
                 include_reference: bool = True, keep_samples: bool = False,
                 progress: Callable[[str], None] | None = print):
        self.train, self.holdout, self.meta = train.reset_index(drop=True), holdout.reset_index(drop=True), meta
        self.specs = [self._spec(g) for g in generators]
        self.metric_names = metrics
        self.seed, self.n_synthetic, self.max_rows = seed, n_synthetic, max_rows
        self.include_reference, self.keep_samples = include_reference, keep_samples
        self.log = progress or (lambda _m: None)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, meta: Metadata, generators, holdout_fraction: float = 0.5,
                       seed: int = 0, **kw) -> "Benchmark":
        sp = make_splits(df, meta, holdout_fraction, seed)
        return cls(sp.train, sp.holdout, sp.meta, generators, seed=seed, **kw)

    @classmethod
    def from_files(cls, path, metadata=None, target=None, generators=(), **kw) -> "Benchmark":
        df, meta = load_table(path, metadata, target)
        return cls.from_dataframe(df, meta, list(generators), **kw)

    @staticmethod
    def _spec(g) -> GeneratorSpec:
        if isinstance(g, GeneratorSpec):
            return g
        if isinstance(g, str):
            return GeneratorSpec(g)
        return GeneratorSpec(**g)

    # ---- metric plumbing ------------------------------------------------------------------------
    def _metric_instances(self):
        names = self.metric_names or metric_registry.names()
        ms = [get_metric(n)() for n in names]
        return sorted(ms, key=lambda m: (m.stage, PILLARS.index(m.pillar) if m.pillar in PILLARS else 9))

    def _score(self, ctx: EvalContext, ms) -> list[MetricResult]:
        out = []
        for m in ms:
            t0 = time.time()
            try:
                res = m.compute(ctx)
                res = res if isinstance(res, list) else [res]
            except Exception as exc:                       # one broken metric must not sink the run
                res = [MetricResult(m.name, m.pillar, None, {"error": repr(exc), "trace": traceback.format_exc(limit=4)},
                                    note=f"metric failed: {exc}")]
            for r in res:
                r.details.setdefault("seconds", round(time.time() - t0, 2))
            out.extend(res)
        return out

    # ---- the run ----------------------------------------------------------------------------------------
    def run(self) -> BenchmarkResult:
        ms = self._metric_instances()
        runs: list[RunResult] = []
        n = self.n_synthetic or len(self.train)

        if self.include_reference:
            self.log("reference: real holdout scored against real train")
            ho = self.holdout.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
            ref = RunResult("real holdout (reference)", "reference", None, None, n_synthetic=len(ho), is_reference=True)
            ctx = EvalContext(self.train, self.holdout, ho, self.meta, self.seed, self.max_rows,
                              PrivacySpec(), "reference", None, is_reference=True)
            ref.results = self._score(ctx, ms)
            runs.append(ref)

        for spec in self.specs:
            cls = get_generator(spec.name)
            for privacy, label in spec.runs():
                run = RunResult(label, spec.name, privacy.epsilon if privacy.is_private else None, None)
                runs.append(run)
                try:
                    gen = cls(seed=self.seed, **spec.params)
                    self.log(f"[{label}] fitting")
                    t0 = time.time()
                    gen.fit(self.train, self.meta, privacy)
                    synth = gen.sample(n, self.seed)
                    run.fit_seconds, run.n_synthetic = round(time.time() - t0, 1), len(synth)
                    run.achieved_epsilon = gen.achieved_epsilon
                    if self.keep_samples:
                        run.synthetic = synth
                    self.log(f"[{label}] scoring ({run.fit_seconds}s to generate {len(synth)} rows)")
                    ctx = EvalContext(self.train, self.holdout, synth, self.meta, self.seed, self.max_rows,
                                      privacy, spec.name, gen.achieved_epsilon)
                    run.results = self._score(ctx, ms)
                except Exception as exc:
                    run.error = f"{type(exc).__name__}: {exc}"
                    self.log(f"[{label}] FAILED: {run.error}")
        info = {"train_rows": len(self.train), "holdout_rows": len(self.holdout), "seed": self.seed,
                "slice": self.meta.slice.name if self.meta.slice else None}
        if self.meta.slice is not None:
            m = self.meta.slice.mask(self.train, self.train)
            info["slice_rows_in_train"] = int(m.sum())
        return BenchmarkResult(runs, self.meta, info)
