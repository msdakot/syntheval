# syntheval

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/msdakot/syntheval/blob/main/notebooks/syntheval_quickstart.ipynb)

An open-source harness for **auditing synthetic tabular data**. Give it real data and a little metadata. It splits off a real holdout, trains the generators you choose (with and without differential privacy), and scores each result on **fidelity, utility and privacy**, then repeats the check on the **rare slice** you care about.

```
Ingest ─▶ Split ─▶ Generate ─▶ Benchmark ─▶ Rare-slice ─▶ Classifier
(data +   (train +  (with /     (fidelity,   rerun        and report
metadata) holdout)  without DP)  utility,    (retention,
                                 privacy)    slice fidelity)
```

Why a rare slice? Averages hide rare events. A generator can erase a 2% cluster while every global score stays green. syntheval treats that as a first-class check.

## Install

One install covers every generator:

```bash
pip install "git+https://github.com/msdakot/syntheval"       # or, from a clone:  pip install -e .
```

That pulls in numpy, pandas, scikit-learn, torch, `ctgan`, `opacus` and `be-great`, so it is a large install (a few GB with torch). TabCascade and DiffLTM are research repositories that are not on PyPI: the first time you use them, syntheval downloads each one into `~/.cache/syntheval`, pinned to the commit it was tested against. That needs `git`. Set `SYNTHEVAL_NO_FETCH=1` to forbid downloads, or `TABCASCADE_HOME` / `DIFFLTM_HOME` to use your own clone.

Prefer conda? `conda env create -f environment.yml && conda activate syntheval`.

## Quick start

```bash
syntheval list                           # which generators and metrics are ready on this machine
syntheval run examples/config.yaml       # writes runs/demo/report.{html,md,json}
```

or from Python:

```python
from syntheval import Benchmark, GeneratorSpec, make_transactions

df, meta = make_transactions(8000)              # simulated table with a planted 2% rare slice
bench = Benchmark.from_dataframe(df, meta, [
    "gaussian_copula",
    GeneratorSpec("privbayes", epsilons=[1, 8]),       # one run per epsilon, plus a non-private run
    GeneratorSpec("ctgan", params={"epochs": 60}),
])
result = bench.run()
print(result.summary().round(3))                # one score per pillar and run
result.save("runs/demo")                        # report.html, report.md, report.json, scores.csv
```

With your own data, provide a CSV or Parquet file and a [metadata file](examples/metadata.yaml):

```python
from syntheval import Benchmark
bench = Benchmark.from_files("customers.csv", metadata="customers.metadata.yaml",
                             generators=["gaussian_copula", "ctgan"])
```

## Generators

| name | family | differential privacy | install |
|---|---|---|---|
| `gaussian_copula` | Gaussian copula | no | included |
| `ctgan` | conditional GAN | no | included |
| `tvae` | variational autoencoder | no | included |
| `tabcascade` | cascaded flow matching | no | downloaded on first use |
| `diffltm` | continuous diffusion | no | downloaded on first use |
| `great` | fine-tuned language model | no | included |
| `privbayes` | differentially private Bayesian network | **yes** | included |
| `dp_sgd` | VAE trained with DP-SGD | **yes** | included |
| `dp_gan` | GAN with a DP-SGD discriminator | **yes** | included |

`epsilons: [...]` on a DP-capable generator runs a sweep. DP is a property of *training*; it cannot be added to a finished generator, so the non-DP generators refuse an epsilon rather than pretend.

## Metrics

Every score is **0 to 1, higher is better**. "n/a" means the metric did not apply (for example, no missing values, or no target column).

| pillar | metrics |
|---|---|
| **Fidelity** | `ks_complement`, `tvd_complement`, `wasserstein`, `correlation`, `cramers_v`, `alpha_precision`, `beta_recall`, `mar_test` |
| **Utility** | `tstr` (train on synthetic, test on real), `model_ranking` |
| **Privacy** | `dcr_holdout`, `authenticity`, `membership_inference`, `differential_privacy` |
| **Rare-case lens** | `rare_retention`, `slice_fidelity` |
| *Stage 6* | `detection` (a real-vs-synthetic classifier that also lists the columns that give the fakes away) |

Definitions, formulas and blind spots: [docs/metrics.md](docs/metrics.md). Every report includes a **real-holdout reference row**: the real holdout scored against the real training data. It is the ceiling a perfect generator could reach, so read each score against it.

## Add your own generator or metric

```python
from syntheval import Generator, register_generator

@register_generator("my_generator")
class MyGenerator(Generator):
    supports_dp = False
    def _fit(self, df, meta, privacy): ...      # train on df
    def _sample(self, n, seed): ...             # return a DataFrame with the same columns
```

Third-party packages can ship plugins through entry points (`syntheval.generators`, `syntheval.metrics`) without touching this repo. See [docs/plugins.md](docs/plugins.md).

## What this does not show

- **No metric here is a privacy guarantee.** Distance checks and attacks can reveal leakage; only differentially private training bounds it. A weak attack gives false comfort.
- **The DP generators are compact re-implementations for benchmarking**, built on Opacus (DP-SGD, DP-GAN) or written from the PrivBayes paper. They have not been audited. Use public bounds in the metadata, otherwise preprocessing leaks.
- **`alpha_precision` / `beta_recall` use the encoded row as the embedding**, not the learned embedding of the original paper, so compare them across generators on the same data, not with published numbers.
- **The rare-case metrics are a proposal.** No standard tail-fidelity metric exists, and small slices give noisy scores. Read the row counts in the details.
- Rankings between generators depend on the data, the training budget and the seed. Run more than one seed before drawing conclusions.
- The research-code adapters (TabCascade, DiffLTM) and GReaT are tested only for mechanics on small data, not for fidelity at scale.

## Project layout

```
src/syntheval/
  data.py, metadata.py        ingest, metadata, train/holdout split
  generators/                 one file per generator plugin
  metrics/                    fidelity.py, utility.py, privacy.py, rare.py, detection.py
  benchmark.py, report.py     the harness and its reports
  cli.py, config.py           `syntheval list | run | demo-data`
tests/  examples/  docs/  notebooks/
```

## License

MIT
