"""YAML configuration for ``syntheval run``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .benchmark import Benchmark, BenchmarkResult, GeneratorSpec
from .data import load_table, make_splits
from .metadata import Metadata, SliceSpec


def run_config(cfg: dict[str, Any] | str | Path, base_dir: str | Path | None = None, log=print) -> BenchmarkResult:
    if not isinstance(cfg, dict):
        path = Path(cfg)
        base_dir = base_dir or path.parent
        cfg = yaml.safe_load(path.read_text())
    base = Path(base_dir or ".")

    def p(x):
        return None if x is None else (base / x if not Path(x).is_absolute() else Path(x))

    data = cfg["data"]
    if data.get("demo"):
        from .datasets import make_transactions
        df, meta = make_transactions(int(data.get("rows", 8000)), seed=int(cfg.get("seed", 0)))
    else:
        meta = Metadata.load(p(data["metadata"])) if data.get("metadata") else None
        df, meta = load_table(p(data["path"]), meta, data.get("target"))
    if cfg.get("slice"):
        meta.slice = SliceSpec(**cfg["slice"])
    seed = int(cfg.get("seed", 0))
    sp = make_splits(df, meta, float(cfg.get("holdout_fraction", 0.5)), seed)
    gens = [GeneratorSpec(**g) for g in cfg["generators"]]
    bench = Benchmark(sp.train, sp.holdout, sp.meta, gens, metrics=cfg.get("metrics"), seed=seed,
                      n_synthetic=cfg.get("n_synthetic"), max_rows=int(cfg.get("max_rows", 4000)),
                      include_reference=bool(cfg.get("include_reference", True)),
                      keep_samples=bool(cfg.get("save_samples", False)), progress=log)
    result = bench.run()
    if cfg.get("output_dir"):
        result.save(p(cfg["output_dir"]), samples=bool(cfg.get("save_samples", False)))
    return result
