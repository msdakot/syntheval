# Writing plugins

## A generator

```python
from syntheval import Generator, register_generator

@register_generator("bootstrap")
class Bootstrap(Generator):
    supports_dp = False                    # True only if fit() honours `privacy` with a real guarantee
    requires = ("some_module",)            # optional: modules that must be importable
    install_hint = "pip install some_module"

    def _fit(self, df, meta, privacy):
        self.df = df

    def _sample(self, n, seed):
        return self.df.sample(n, replace=True, random_state=seed)
```

- `df` is the real training table, `meta` the `Metadata` (column types, target, bounds, slice).
- `privacy` is a `PrivacySpec(epsilon, delta)`; `privacy.is_private` is False for a normal run. If your generator does
  support DP, set `self.achieved_epsilon` after training so the report can show it.
- `_sample` may return any dtypes; the base class restores the real table's column order and dtypes.
- Import heavy dependencies inside `_fit` / `_sample` so `import syntheval` stays light.

## A metric

```python
from syntheval import Metric, register_metric

@register_metric("row_count_ratio")
class RowCountRatio(Metric):
    pillar = "fidelity"        # fidelity | utility | privacy | rare
    stage = 4                  # 4 benchmark, 5 rare slice, 6 classifier and report
    def compute(self, ctx):    # ctx.train, ctx.holdout, ctx.synth, ctx.meta, ctx.cache
        a, b = len(ctx.synth), len(ctx.train)
        return self.result(min(a, b) / max(a, b), {"synthetic": a, "train": b})
```

Keep to the convention: **0 to 1, higher is better**, `None` when the metric does not apply (with a `note`). Put the
detail (per-column scores, raw numbers) in `details`. Use `ctx.cache` to share an expensive computation between
metrics, and `ctx.is_reference` if your metric needs to behave differently for the real-holdout reference row.

## Shipping a plugin as a package

```toml
[project.entry-points."syntheval.generators"]
bootstrap = "my_package.generators:Bootstrap"

[project.entry-points."syntheval.metrics"]
row_count_ratio = "my_package.metrics:RowCountRatio"
```

After `pip install`, `syntheval list` shows them and a config can use them by name. A plugin that fails to import is
skipped with a warning; it never takes the harness down.
