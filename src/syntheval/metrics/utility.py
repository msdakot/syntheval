"""Data utility: does a model trained on synthetic data work on real data?"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, r2_score, roc_auc_score, roc_curve
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..encoding import DenseEncoder
from ..registry import register_metric
from .base import EvalContext, Metric

CLF = {
    "logreg": lambda s: LogisticRegression(max_iter=300),
    "forest": lambda s: RandomForestClassifier(n_estimators=80, max_depth=12, n_jobs=-1, random_state=s),
    "boosting": lambda s: HistGradientBoostingClassifier(max_iter=80, random_state=s),
    "knn": lambda s: KNeighborsClassifier(n_neighbors=15),
    "tree": lambda s: DecisionTreeClassifier(max_depth=8, random_state=s),
}
REG = {
    "ridge": lambda s: Ridge(),
    "forest": lambda s: RandomForestRegressor(n_estimators=80, max_depth=12, n_jobs=-1, random_state=s),
    "boosting": lambda s: HistGradientBoostingRegressor(max_iter=80, random_state=s),
    "knn": lambda s: KNeighborsRegressor(n_neighbors=15),
    "tree": lambda s: DecisionTreeRegressor(max_depth=8, random_state=s),
}


def _tpr_at_fpr(y, p, fpr_level=0.01):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_level, fpr, tpr))


def _fit_score(ctx, name, make, Xtr, ytr, Xte, yte, classification, classes):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if classification and len(np.unique(ytr)) < 2:       # e.g. a generator that never produced the rare class
            return {"auroc": 0.5, "auprc": float(np.mean(yte == classes[-1])), "macro_f1": 0.0,
                    "tpr_at_1pct_fpr": 0.0, "primary": 0.5}
        model = make(ctx.seed).fit(Xtr, ytr)
        if not classification:
            r2 = float(r2_score(yte, model.predict(Xte)))
            return {"r2": r2, "primary": r2}
        proba = model.predict_proba(Xte)
        known = list(model.classes_)
        full = np.zeros((len(Xte), len(classes)))
        for j, cl in enumerate(known):
            full[:, classes.index(cl)] = proba[:, j]
        pred = np.asarray(classes)[full.argmax(1)]
        out = {"macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0))}
        if len(classes) == 2:
            pos = classes.index(_positive(ctx, yte, classes))
            yb = (yte == classes[pos]).astype(int)
            out["auroc"] = float(roc_auc_score(yb, full[:, pos])) if 0 < yb.sum() < len(yb) else 0.5
            out["auprc"] = float(average_precision_score(yb, full[:, pos])) if yb.sum() else 0.0
            out["tpr_at_1pct_fpr"] = _tpr_at_fpr(yb, full[:, pos]) if 0 < yb.sum() < len(yb) else 0.0
        else:
            present = [i for i, cl in enumerate(classes) if (yte == cl).any()]
            Y = np.column_stack([(yte == classes[i]).astype(int) for i in present])
            out["auroc"] = float(np.mean([roc_auc_score(Y[:, k], full[:, i]) for k, i in enumerate(present)
                                           if 0 < Y[:, k].sum() < len(Y)]))
            out["auprc"] = float(np.mean([average_precision_score(Y[:, k], full[:, i]) for k, i in enumerate(present)]))
        out["primary"] = out["auroc"]
        return out


def _positive(ctx, y, classes):
    """The rarest class is the one that matters."""
    vals, counts = np.unique(y, return_counts=True)
    return vals[np.argmin(counts)] if len(vals) else classes[-1]


def _tstr(ctx: EvalContext):
    if "tstr" in ctx.cache:
        return ctx.cache["tstr"]
    meta = ctx.meta
    if not meta.target:
        ctx.cache["tstr"] = None
        return None
    classification = meta.task != "regression"
    tgt = meta.target
    enc = DenseEncoder(meta.without(tgt)).fit(ctx.train)
    synth_tr, test = ctx.synth, ctx.holdout
    if ctx.is_reference:                                   # train and test must not share rows
        half = len(ctx.holdout) // 2
        synth_tr, test = ctx.holdout.iloc[:half], ctx.holdout.iloc[half:]
    cap = max(ctx.max_rows * 2, 8000)
    real_tr, synth_tr, test = ctx.sample(ctx.train, cap), ctx.sample(synth_tr, cap, 1), ctx.sample(test, cap, 2)
    Xr, Xs, Xte = enc.transform(real_tr), enc.transform(synth_tr), enc.transform(test)
    if classification:
        classes = sorted(set(ctx.train[tgt].astype(str)) | set(test[tgt].astype(str)))
        yr, ys, yte = (real_tr[tgt].astype(str).to_numpy(), synth_tr[tgt].astype(str).to_numpy(),
                       test[tgt].astype(str).to_numpy())
    else:
        classes = []
        yr, ys, yte = real_tr[tgt].to_numpy(float), synth_tr[tgt].to_numpy(float), test[tgt].to_numpy(float)
        ok_r, ok_s, ok_t = ~np.isnan(yr), ~np.isnan(ys), ~np.isnan(yte)
        Xr, yr, Xs, ys, Xte, yte = Xr[ok_r], yr[ok_r], Xs[ok_s], ys[ok_s], Xte[ok_t], yte[ok_t]
    models = CLF if classification else REG
    out = {"real": {}, "synth": {}, "classification": classification}
    for name, make in models.items():
        out["real"][name] = _fit_score(ctx, name, make, Xr, yr, Xte, yte, classification, classes)
        out["synth"][name] = _fit_score(ctx, name, make, Xs, ys, Xte, yte, classification, classes) if len(ys) > 5 else \
            {"primary": 0.5 if classification else -1.0}
    ctx.cache["tstr"] = out
    return out


@register_metric("tstr")
class TrainSyntheticTestReal(Metric):
    pillar = "utility"
    description = "Train on synthetic, test on the real holdout, compared with training on real."

    def compute(self, ctx: EvalContext):
        r = _tstr(ctx)
        if r is None:
            return self.result(None, note="no target column in the metadata")
        floor = 0.5 if r["classification"] else 0.0
        real_p = float(np.mean([v["primary"] for v in r["real"].values()]))
        syn_p = float(np.mean([v["primary"] for v in r["synth"].values()]))
        if real_p - floor < 0.02:
            return self.result(None, {"real": r["real"], "synth": r["synth"]},
                               note="models trained on real data barely beat chance; the comparison is uninformative")
        value = 1.0 - min(max((real_p - syn_p) / (real_p - floor), 0.0), 1.0)
        details = {"metric": "auroc" if r["classification"] else "r2", "real": r["real"], "synth": r["synth"],
                   "mean_real": real_p, "mean_synth": syn_p}
        if r["classification"] and "tpr_at_1pct_fpr" in next(iter(r["real"].values())):
            details["rare_class_tpr_at_1pct_fpr"] = {
                "real": float(np.mean([v["tpr_at_1pct_fpr"] for v in r["real"].values()])),
                "synth": float(np.mean([v["tpr_at_1pct_fpr"] for v in r["synth"].values()])),
            }
        return self.result(value, details)


@register_metric("model_ranking")
class ModelRankingAgreement(Metric):
    pillar = "utility"
    description = "Do models rank the same when trained on synthetic and on real data? (Spearman, rescaled to 0-1.)"

    def compute(self, ctx: EvalContext):
        r = _tstr(ctx)
        if r is None:
            return self.result(None, note="no target column in the metadata")
        names = list(r["real"])
        a = [r["real"][n]["primary"] for n in names]
        b = [r["synth"][n]["primary"] for n in names]
        if np.ptp(a) < 1e-9 or np.ptp(b) < 1e-9:
            return self.result(None, {"real": dict(zip(names, a)), "synth": dict(zip(names, b))},
                               note="all models tie; the ranking is noise")
        rho = float(stats.spearmanr(a, b).statistic)
        return self.result((rho + 1) / 2, {"spearman": rho, "real": dict(zip(names, a)), "synth": dict(zip(names, b))})
