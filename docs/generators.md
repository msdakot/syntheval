# Generators

All generators share one interface: `fit(df, meta, privacy)` then `sample(n)`. Missing numeric values are handled
inside each plugin (a hidden indicator column, or native support in TabCascade), so a generator can learn that
income is missing more often online.

## Built in, no extra dependencies

**`gaussian_copula`**: empirical marginals plus one Gaussian copula. Fast and a good floor: it matches means and
pairwise correlation well and typically misses structure that lives in a rare cluster.

**`privbayes`** (differentially private): Zhang et al., SIGMOD 2014. Numeric columns are binned over the *public*
`bounds` in the metadata, a degree-`degree` Bayesian network is chosen with the exponential mechanism, and each
conditional table is released with Laplace noise. `beta` splits the budget between structure and tables.
Parameters: `degree=2`, `bins=12`, `beta=0.3`.

## `pip install "syntheval[ctgan]"`

**`ctgan`**, **`tvae`**: the `ctgan` package (Xu et al., NeurIPS 2019). Parameters are passed through
(`epochs`, `batch_size`, `generator_dim`, ...).

## `pip install "syntheval[dp]"`

**`dp_sgd`**: a tabular VAE trained with DP-SGD through Opacus. **`dp_gan`**: a GAN whose discriminator is trained with
DP-SGD (Xie et al., 2018); the generator never sees real rows. Both report `achieved_epsilon` from the Opacus
accountant. Parameters: `epochs`, `batch_size`, `hidden`, `lr`, `max_grad_norm`, `device`.

Delta defaults to `min(1e-5, 1 / (10 n))`; set `delta` on the `GeneratorSpec` to override.

## `pip install "syntheval[great]"`

**`great`**: GReaT (Borisov et al., ICLR 2023) via `be_great`. Rows are written as text and a language model is
fine-tuned on them. Parameters: `llm="distilgpt2"`, `epochs`, `batch_size`, `max_length`, `guided_sampling`. It is slow on
CPU, and an under-trained model writes rows that cannot be parsed (the adapter then falls back to guided decoding and
raises if it still gets nothing).

## Research code: TabCascade and DiffLTM

These two are research repositories without a package on PyPI, so the adapters drive a local copy.

**`tabcascade`** (cascaded flow matching, Mueller, Gruber and Fok, ICML 2026):

```bash
git clone https://github.com/muellermarkus/tabcascade
pip install omegaconf einops torch-ema tqdm
export TABCASCADE_HOME=$PWD/tabcascade        # or pass repo_path="..." in the generator params
```

Parameters: `steps` (training steps of the low-resolution model, default 3000), `generation_steps`.

**`diffltm`** (continuous diffusion with learned categorical embeddings, Granica; arXiv 2610.30472):

```bash
pip install --no-deps git+https://github.com/granica-ai/DiffLTM
# or: git clone it and  export DIFFLTM_HOME=/path/to/DiffLTM
```

`--no-deps` because the project pins exact versions of numpy, pandas and scikit-learn. Its own entry points work on
named datasets, so the adapter reuses its model, preprocessor and sampler and trains with a compact loop.
Parameters: `epochs`, `batch_size`, `lr`, `sampling_steps`, plus model options (`width`, `depth`, `embedding_dim`, `backbone`).

Both adapters were checked on small simulated data for mechanics. Their defaults are small so a laptop run finishes;
raise `steps` / `epochs` for real use, and expect to tune them.
