import numpy as np
import pandas as pd
import pytest

from syntheval import (Benchmark, EvalContext, Generator, GeneratorSpec, Metadata, Metric, PrivacySpec,
                       SliceSpec, generators, get_generator, infer_metadata, metrics, register_generator,
                       register_metric)


def test_builtins_are_registered():
    assert {"gaussian_copula", "privbayes", "ctgan", "tvae", "tabcascade", "diffltm", "great",
            "dp_sgd", "dp_gan"} <= set(generators.names())
    assert {"ks_complement", "tvd_complement", "wasserstein", "correlation", "cramers_v", "alpha_precision",
            "beta_recall", "mar_test", "tstr", "model_ranking", "dcr_holdout", "authenticity",
            "membership_inference", "differential_privacy", "rare_retention", "slice_fidelity",
            "detection"} <= set(metrics.names())


def test_dp_capable_generators():
    assert {n for n in generators.names() if get_generator(n).supports_dp} == {"privbayes", "dp_sgd", "dp_gan"}


def test_metadata_roundtrip_and_slice(demo, tmp_path):
    df, meta = demo
    meta.save(tmp_path / "m.json")
    again = Metadata.load(tmp_path / "m.json")
    assert again.columns == meta.columns and again.slice.query == meta.slice.query
    mask = meta.slice_mask(df)
    assert mask.sum() == df.is_fraud.sum()
    freq = SliceSpec(column="channel", max_frequency=0.2).mask(df)
    assert freq.sum() == (df.channel == "atm").sum()           # atm is ~10% of rows


def test_infer_metadata(demo):
    df, _ = demo
    m = infer_metadata(df, target="is_fraud")
    assert m.columns["is_fraud"] == "categorical" and m.columns["amount"] == "numeric"
    assert m.task == "classification"


def test_split_keeps_slice_on_both_sides(splits):
    assert splits.train.is_fraud.sum() > 0 and splits.holdout.is_fraud.sum() > 0
    assert abs(len(splits.train) - len(splits.holdout)) <= 1


def test_gaussian_copula_schema_and_missingness(splits):
    g = get_generator("gaussian_copula")(seed=0).fit(splits.train, splits.meta)
    s = g.sample(1500)
    assert list(s.columns) == list(splits.train.columns) and len(s) == 1500
    assert s.age.dtype == splits.train.age.dtype
    assert 0.1 < s.income.isna().mean() < 0.35               # real is about 0.2
    assert set(s.channel.dropna()) <= set(splits.train.channel)


def test_privbayes_runs_private_and_not(splits):
    for eps in (None, 2.0):
        g = get_generator("privbayes")(seed=0).fit(splits.train, splits.meta, PrivacySpec(eps))
        s = g.sample(500)
        assert len(s) == 500 and list(s.columns) == list(splits.train.columns)


def test_non_dp_generator_refuses_epsilon(splits):
    with pytest.raises(ValueError, match="does not support differential privacy"):
        get_generator("gaussian_copula")().fit(splits.train, splits.meta, PrivacySpec(1.0))


def test_research_repos_can_be_forbidden_from_downloading(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNTHEVAL_NO_FETCH", "1")
    monkeypatch.setenv("SYNTHEVAL_CACHE", str(tmp_path))
    monkeypatch.delenv("TABCASCADE_HOME", raising=False)
    ok, why = get_generator("tabcascade").check_available()
    assert not ok and "downloads are off" in why


def test_plugin_generator_and_metric(splits):
    @register_generator("test_resampler")
    class Resampler(Generator):
        def _fit(self, df, meta, privacy):
            self.df = df

        def _sample(self, n, seed):
            return self.df.sample(n, replace=True, random_state=seed)

    @register_metric("test_row_ratio")
    class RowRatio(Metric):
        pillar = "fidelity"

        def compute(self, ctx):
            return self.result(min(len(ctx.synth), len(ctx.train)) / max(len(ctx.synth), len(ctx.train)))

    res = Benchmark(splits.train, splits.holdout, splits.meta, ["test_resampler"],
                    metrics=["test_row_ratio", "dcr_holdout"], include_reference=False, progress=None).run()
    run = res.runs[0]
    assert run.error is None and run.value("test_row_ratio") == 1.0
    assert run.value("dcr_holdout") < 0.2                    # a bootstrap of the training rows is a copy


def test_end_to_end_report(splits, tmp_path):
    bench = Benchmark(splits.train, splits.holdout, splits.meta,
                      [GeneratorSpec("gaussian_copula"), GeneratorSpec("privbayes", epsilons=[1.0])],
                      seed=0, max_rows=1200, progress=None)
    res = bench.run()
    labels = [r.label for r in res.runs]
    assert labels == ["real holdout (reference)", "gaussian_copula", "privbayes (eps=inf)", "privbayes (eps=1)"]
    assert all(r.error is None for r in res.runs)
    ref = res.runs[0]
    assert ref.value("ks_complement") > 0.95 and ref.value("detection") > 0.8
    assert ref.value("membership_inference") > 0.9
    out = res.save(tmp_path)
    for f in ("report.json", "report.md", "report.html", "scores.csv"):
        assert (out / f).exists()
    assert "Pillar scores" in (out / "report.md").read_text()


def test_metrics_separate_good_from_bad(splits):
    meta = splits.meta
    good = splits.holdout
    bad = splits.holdout.sample(frac=1, random_state=0).copy()
    for c in bad.columns:                                      # destroy every dependence between columns
        bad[c] = bad[c].sample(frac=1, random_state=hash(c) % 1000).to_numpy()
    kw = dict(train=splits.train, holdout=splits.holdout, meta=meta, max_rows=1500)
    for name in ("cramers_v", "correlation", "detection"):
        m = get_metric_instance(name)
        g = m.compute(EvalContext(synth=good, **kw)).value
        b = m.compute(EvalContext(synth=bad, **kw)).value
        assert g is not None and b is not None and g > b, name


def get_metric_instance(name):
    from syntheval import get_metric
    return get_metric(name)()


def test_rare_retention_sees_a_deleted_slice(splits):
    ctx = EvalContext(train=splits.train, holdout=splits.holdout, meta=splits.meta,
                      synth=splits.holdout[splits.holdout.is_fraud == 0])
    r = get_metric_instance("rare_retention").compute(ctx)
    assert r.value < 0.6 and r.details["rate_synth"] == 0
    assert get_metric_instance("slice_fidelity").compute(ctx).value == 0.0


@pytest.mark.slow
def test_dp_sgd_hits_its_epsilon(splits):
    pytest.importorskip("opacus")
    g = get_generator("dp_sgd")(seed=0, epochs=3).fit(splits.train, splits.meta, PrivacySpec(4.0))
    assert abs(g.achieved_epsilon - 4.0) < 0.2
    assert len(g.sample(100)) == 100


@pytest.mark.slow
def test_dp_gan_runs(splits):
    pytest.importorskip("opacus")
    g = get_generator("dp_gan")(seed=0, epochs=3).fit(splits.train, splits.meta, PrivacySpec(8.0))
    assert g.achieved_epsilon <= 8.2 and len(g.sample(100)) == 100
