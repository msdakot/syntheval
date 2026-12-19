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

## Walkthrough: the six-step audit

The audit has six stages: **ingest, split, generate, benchmark, rare-slice rerun, classifier and report**. The code below runs all of them on a simulated card-transaction table (10,000 rows, about 2% fraud) where the fraud rows are the rare slice. The numbers shown are from one run with one seed, so they show how to read the output, not which generator is better. The same steps are in a [Colab notebook](notebooks/syntheval_quickstart.ipynb) with more generators.

### 1. Ingest: data and metadata

Metadata says which columns are numeric or categorical, what the target is, which numeric ranges are public (needed for a meaningful differential-privacy claim), and **what the rare slice is**.

```python
from syntheval import make_transactions

df, meta = make_transactions(10_000, seed=0)    # or Benchmark.from_files("my.csv", metadata="my.yaml")
print(df.shape, "fraud rate", round(df.is_fraud.mean(), 3))
print("slice:", meta.slice.query, "| target:", meta.target)
```
```
(10000, 8) fraud rate 0.019
slice: is_fraud == 1 | target: is_fraud
```

### 2. Split: train and a real holdout

The generator trains on the train half only. The holdout stays untouched: every "real" comparison uses it, and the privacy checks need it to tell memorised rows from unseen ones. The split is stratified so the rare slice exists on both sides.

```python
from syntheval import make_splits

sp = make_splits(df, meta, holdout_fraction=0.5, seed=0)
print(len(sp.train), len(sp.holdout), "| fraud rows:", int(sp.train.is_fraud.sum()), int(sp.holdout.is_fraud.sum()))
```
```
5000 5000 | fraud rows: 95 95
```

### 3. Generate: with and without differential privacy

Any generator in the table below is called the same way. Differential privacy is a property of training, so a private run is a separate fit with a privacy budget.

```python
from syntheval import PrivacySpec, get_generator

gen = get_generator("gaussian_copula")()
gen.fit(sp.train, sp.meta)
synth = gen.sample(5000)                                       # no privacy

dp = get_generator("privbayes")()
dp.fit(sp.train, sp.meta, PrivacySpec(epsilon=4))              # trained under epsilon = 4
dp_synth = dp.sample(5000)
```

### 4. Benchmark: fidelity, utility, privacy

`Benchmark` runs the generators, scores every metric, and adds a **reference row**: the real holdout scored against the real training data, the ceiling a perfect generator could reach. An `epsilons` list trains the generator once per budget, plus once without privacy.

```python
from syntheval import Benchmark, GeneratorSpec

bench = Benchmark(sp.train, sp.holdout, sp.meta,
                  ["gaussian_copula", GeneratorSpec("privbayes", epsilons=[1, 4])], seed=0)
result = bench.run()
print(result.summary().round(2))
```
```
                          fidelity  utility  privacy  rare
run
real holdout (reference)      0.98     0.95     0.99  0.97
gaussian_copula               0.92     0.46     1.00  0.89
privbayes (eps=inf)           0.65     0.74     0.96  0.84
privbayes (eps=1)             0.58     0.71     0.82  0.58
privbayes (eps=4)             0.62     0.87     0.88  0.61
```

`result.table()` has one column per metric. The copula looks excellent on column-wise fidelity (`ks_complement` 0.97) yet its `tstr` score, a fraud model trained on its output and tested on real rows, is only 0.27. The average hid what the model needed.

### 5. Rare-slice rerun

The same run also scores the slice you defined in the metadata: how often it appears (`rare_retention`) and how faithful the slice rows are (`slice_fidelity`).

```python
for r in result.runs:
    d = next(m.details for m in r.results if m.name == "rare_retention")
    print(f"{r.label:<26} fraud share {d['rate_synth']:.3f} (real {d['rate_real']:.3f})  "
          f"retention {r.value('rare_retention'):.2f}  slice fidelity {r.value('slice_fidelity'):.2f}")
```
```
real holdout (reference)   fraud share 0.019 (real 0.019)  retention 1.00  slice fidelity 0.94
gaussian_copula            fraud share 0.018 (real 0.019)  retention 0.98  slice fidelity 0.79
privbayes (eps=inf)        fraud share 0.017 (real 0.019)  retention 0.84  slice fidelity 0.85
privbayes (eps=1)          fraud share 0.254 (real 0.019)  retention 0.54  slice fidelity 0.61
privbayes (eps=4)          fraud share 0.153 (real 0.019)  retention 0.56  slice fidelity 0.66
```

Tighter privacy distorts the rare class: at epsilon 1 the private generator writes a fraud share of 25%, not 2%, so the slice is "present" but wrong. This is why the DP sweep reports rare-case scores next to the privacy scores.

### 6. Classifier and report

A boosted-tree classifier tries to tell real from synthetic rows (`detection`, 1 is best) and names the columns it leaned on. Then save the report.

```python
for r in result.runs:
    det = next(m for m in r.results if m.name == "detection")
    top = ", ".join(c for c, _ in det.details["giveaway_columns"][:2])
    print(f"{r.label:<26} detection {det.value:.2f}   gives it away: {top}")

result.save("runs/audit")      # report.html, report.md, report.json, scores.csv
```
```
real holdout (reference)   detection 1.00   gives it away: tenure_months, is_fraud
gaussian_copula            detection 0.71   gives it away: income, channel
privbayes (eps=inf)        detection 0.06   gives it away: amount, income
privbayes (eps=1)          detection 0.01   gives it away: amount, income
privbayes (eps=4)          detection 0.03   gives it away: amount, income
```

A low detection score is a to-do list: the named column is where the synthetic data departs from the real data. A score near 1 means the classifier cannot tell them apart, so read it next to the privacy scores, because a perfect copy also scores 1.

### On your own data

```python
from syntheval import Benchmark
bench = Benchmark.from_files("customers.csv", metadata="customers.metadata.yaml",
                             generators=["gaussian_copula", "ctgan"])
bench.run().save("runs/customers")
```

The [metadata file](examples/metadata.yaml) lists column types, the target, public numeric bounds and the rare slice (a pandas query such as `"churned == 1"`, or a frequency rule).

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
