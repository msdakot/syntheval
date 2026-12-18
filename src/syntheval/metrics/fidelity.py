"""Data fidelity: does the synthetic data look like the real data?

Every score is oriented so that 1 is best. Comparisons use the real *training* rows by default, because that is the
distribution the generator was asked to learn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors

from ..encoding import DenseEncoder, TreeEncoder, MISSING_TOKEN
from ..registry import register_metric
from .base import EvalContext, Metric


def _mean(d: dict[str, float]) -> float | None:
    v = [x for x in d.values() if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


# ---- accuracy: column-wise ----------------------------------------------------------------------

@register_metric("ks_complement")
class KSComplement(Metric):
    pillar = "fidelity"
    description = "1 - max gap between real and synthetic CDFs, per numeric column."

    def compute(self, ctx: EvalContext):
        per = {}
        for c in ctx.meta.numeric:
            r, s = ctx.train[c].dropna(), ctx.synth[c].dropna()
            per[c] = 0.0 if len(s) == 0 or len(r) == 0 else 1.0 - stats.ks_2samp(r, s).statistic
        return self.result(_mean(per), {"per_column": per})


@register_metric("tvd_complement")
class TVDComplement(Metric):
    pillar = "fidelity"
    description = "1 - total variation distance between category frequencies, per categorical column."

    def compute(self, ctx: EvalContext):
        per = {}
        for c in ctx.meta.categorical:
            r = ctx.train[c].astype(object).where(ctx.train[c].notna(), MISSING_TOKEN).astype(str).value_counts(normalize=True)
            s = ctx.synth[c].astype(object).where(ctx.synth[c].notna(), MISSING_TOKEN).astype(str).value_counts(normalize=True)
            idx = r.index.union(s.index)
            per[c] = 1.0 - 0.5 * float(np.abs(r.reindex(idx, fill_value=0) - s.reindex(idx, fill_value=0)).sum())
        return self.result(_mean(per), {"per_column": per})


@register_metric("wasserstein")
class Wasserstein(Metric):
    pillar = "fidelity"
    description = "1 - Wasserstein-1 distance scaled by the real range, per numeric column."

    def compute(self, ctx: EvalContext):
        per = {}
        for c in ctx.meta.numeric:
            r, s = ctx.train[c].dropna().to_numpy(float), ctx.synth[c].dropna().to_numpy(float)
            if len(r) == 0 or len(s) == 0:
                per[c] = 0.0
                continue
            width = r.max() - r.min()
            per[c] = 1.0 if width == 0 else 1.0 - min(1.0, stats.wasserstein_distance(r, s) / width)
        return self.result(_mean(per), {"per_column": per})


# ---- accuracy: pair-wise --------------------------------------------------------------------------

@register_metric("correlation")
class CorrelationDelta(Metric):
    pillar = "fidelity"
    description = "1 - |rho_real - rho_synth| / 2 (Spearman), over numeric pairs with |rho_real| >= 0.3."

    def compute(self, ctx: EvalContext):
        cols = ctx.meta.numeric
        thr = self.params.get("min_abs_corr", 0.3)
        if len(cols) < 2 or len(ctx.synth) < 3:
            return self.result(None, note="needs two numeric columns")
        R = ctx.train[cols].corr(method="spearman")
        S = ctx.synth[cols].corr(method="spearman")
        per = {}
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                rho = R.loc[a, b]
                if np.isfinite(rho) and abs(rho) >= thr:
                    sv = S.loc[a, b]
                    per[f"{a}~{b}"] = 0.0 if not np.isfinite(sv) else 1.0 - abs(rho - sv) / 2
        if not per:
            return self.result(None, note=f"no numeric pair with |rho| >= {thr} in the real data")
        return self.result(_mean(per), {"per_pair": per})


def _bin_numeric(real: pd.Series, other: pd.Series, bins: int = 6):
    edges = np.unique(np.nanquantile(real.to_numpy(float), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.array([-np.inf, np.inf])
    edges = edges.copy()
    edges[0], edges[-1] = -np.inf, np.inf

    def f(s):
        code = np.digitize(s.to_numpy(float), edges[1:-1]).astype(object)
        return pd.Series(np.where(s.isna(), MISSING_TOKEN, code), index=s.index)

    return f(real), f(other)


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a, b)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    n = tab.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


@register_metric("cramers_v")
class CramersV(Metric):
    pillar = "fidelity"
    description = "1 - mean |V_real - V_synth| over column pairs (numeric columns binned)."

    def compute(self, ctx: EvalContext):
        meta = ctx.meta
        real, synth = {}, {}
        for c in meta.categorical:
            real[c] = ctx.train[c].astype(object).where(ctx.train[c].notna(), MISSING_TOKEN).astype(str)
            synth[c] = ctx.synth[c].astype(object).where(ctx.synth[c].notna(), MISSING_TOKEN).astype(str)
        for c in meta.numeric:
            real[c], synth[c] = _bin_numeric(ctx.train[c], ctx.synth[c])
        cols = list(real)
        if len(cols) < 2 or len(ctx.synth) < 3:
            return self.result(None, note="needs two columns")
        per = {}
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                per[f"{a}~{b}"] = 1.0 - abs(_cramers_v(real[a], real[b]) - _cramers_v(synth[a], synth[b]))
        return self.result(_mean(per), {"per_pair": per})


# ---- accuracy: sample-level / diversity: alpha-precision and beta-recall -------------------------

def _alpha_beta(ctx: EvalContext) -> dict:
    """Simplified alpha-precision / beta-recall (Alaa et al., ICML 2022).

    The original learns a one-class embedding; here the embedding is the standardised, one-hot-encoded row. Values are
    therefore not comparable with published numbers, only across generators on the same data.
    """
    if "alpha_beta" in ctx.cache:
        return ctx.cache["alpha_beta"]
    enc = DenseEncoder(ctx.meta).fit(ctx.train)
    n = min(len(ctx.train), len(ctx.synth), ctx.max_rows // 2)
    R = enc.transform(ctx.sample(ctx.train, n, 1))
    S = enc.transform(ctx.sample(ctx.synth, n, 2))
    alphas = np.linspace(0.0, 1.0, 21)
    cR, cS = R.mean(0), S.mean(0)
    dR, dS = np.linalg.norm(R - cR, axis=1), np.linalg.norm(S - cS, axis=1)
    dS_to_R = np.linalg.norm(S - cR, axis=1)
    prec = np.array([(dS_to_R <= np.quantile(dR, a)).mean() for a in alphas])
    # beta-recall: a real row x counts if its nearest synthetic row y is typical for S (inside the beta-ball)
    # and close to x (within a typical real-to-real neighbour distance).
    nn_s = NearestNeighbors(n_neighbors=1).fit(S)
    d_xy, idx = nn_s.kneighbors(R)
    d_xy, idx = d_xy[:, 0], idx[:, 0]
    nn_r = NearestNeighbors(n_neighbors=2).fit(R)
    rho = np.quantile(nn_r.kneighbors(R)[0][:, 1], 0.99)
    close = d_xy <= rho
    rec = np.array([(close & (dS[idx] <= np.quantile(dS, b))).mean() for b in alphas])

    def integrated(curve):          # Alaa et al.: 1 - 2 * integral |curve(a) - a| da  (1 = on the diagonal)
        f = np.abs(curve - alphas)
        return float(1 - 2 * np.sum((f[1:] + f[:-1]) / 2 * np.diff(alphas)))

    out = {"alpha_precision": integrated(prec), "beta_recall": integrated(rec),
           "alpha_curve": prec.tolist(), "beta_curve": rec.tolist(), "n_rows": int(n)}
    ctx.cache["alpha_beta"] = out
    return out


@register_metric("alpha_precision")
class AlphaPrecision(Metric):
    pillar = "fidelity"
    description = "Realism of individual synthetic rows: how close the precision curve over alpha is to the ideal diagonal."

    def compute(self, ctx: EvalContext):
        if len(ctx.synth) < 10:
            return self.result(0.0, note="too few synthetic rows")
        r = _alpha_beta(ctx)
        return self.result(r["alpha_precision"], {"curve": r["alpha_curve"], "rows_used": r["n_rows"]},
                           note="identity embedding; compare across generators, not with published values")


@register_metric("beta_recall")
class BetaRecall(Metric):
    pillar = "fidelity"
    description = "Coverage of the real data: how close the recall curve over beta is to the ideal diagonal."

    def compute(self, ctx: EvalContext):
        if len(ctx.synth) < 10:
            return self.result(0.0, note="too few synthetic rows")
        r = _alpha_beta(ctx)
        return self.result(r["beta_recall"], {"curve": r["beta_curve"], "rows_used": r["n_rows"]},
                           note="identity embedding; compare across generators, not with published values")


# ---- missingness -------------------------------------------------------------------------------------

@register_metric("mar_test")
class MissingnessMechanism(Metric):
    pillar = "fidelity"
    description = "Does missingness depend on the other columns in the synthetic data the way it does in the real data?"

    def compute(self, ctx: EvalContext):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import cross_val_predict, train_test_split

        min_rate, min_rows = self.params.get("min_rate", 0.01), self.params.get("min_rows", 30)
        per, detail = {}, {}
        for c in ctx.meta.numeric + ctx.meta.categorical:
            r_miss = ctx.train[c].isna()
            if r_miss.mean() < min_rate or r_miss.sum() < min_rows:
                continue
            enc = TreeEncoder(ctx.meta, exclude=[c]).fit(ctx.train)
            if not enc.columns:
                continue

            def auc_and_top(df):
                y = df[c].isna().to_numpy().astype(int)
                if y.sum() < 10 or y.sum() > len(y) - 10:
                    return 0.5, []
                X = enc.transform(df)
                clf = HistGradientBoostingClassifier(max_iter=60, categorical_features=enc.categorical_mask or None,
                                                     random_state=ctx.seed)
                p = cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1]
                auc = roc_auc_score(y, p)
                Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=ctx.seed, stratify=y)
                clf.fit(Xa, ya)
                imp = permutation_importance(clf, Xb, yb, n_repeats=2, random_state=ctx.seed, scoring="roc_auc")
                top = [enc.columns[i] for i in np.argsort(-imp.importances_mean)[:3]]
                return float(auc), top

            a_r, top_r = auc_and_top(ctx.sample(ctx.train, ctx.max_rows))
            a_s, top_s = auc_and_top(ctx.sample(ctx.synth, ctx.max_rows, 1))
            per[c] = 1.0 - abs(a_r - a_s)
            detail[c] = {"auc_real": a_r, "auc_synth": a_s, "top_predictors_real": top_r,
                         "top_predictors_synth": top_s,
                         "top_overlap": len(set(top_r) & set(top_s)) / max(len(top_r), 1)}
        if not per:
            return self.result(None, note="no column with enough missing values in the real data")
        return self.result(_mean(per), {"per_column": per, "columns": detail})
