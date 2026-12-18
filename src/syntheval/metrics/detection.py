"""Stage 6: the real-vs-synthetic classifier."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..encoding import TreeEncoder
from ..registry import register_metric
from .base import EvalContext, Metric


@register_metric("detection")
class DetectionScore(Metric):
    pillar = "fidelity"
    stage = 6
    description = "Cross-validated boosted trees try to separate real from synthetic rows. 1 means indistinguishable."

    def compute(self, ctx: EvalContext):
        n = min(len(ctx.train), len(ctx.synth), ctx.max_rows * 2)
        if n < 50:
            return self.result(None, note="too few rows")
        real, synth = ctx.sample(ctx.train, n, 21), ctx.sample(ctx.synth, n, 22)
        enc = TreeEncoder(ctx.meta).fit(ctx.train)
        X = np.vstack([enc.transform(real), enc.transform(synth)])
        y = np.r_[np.zeros(len(real)), np.ones(len(synth))].astype(int)
        aucs, imps = [], []
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=ctx.seed).split(X, y)):
            clf = HistGradientBoostingClassifier(max_iter=80, categorical_features=enc.categorical_mask or None,
                                                 random_state=ctx.seed).fit(X[a], y[a])
            aucs.append(roc_auc_score(y[b], clf.predict_proba(X[b])[:, 1]))
            if k < 2:
                imps.append(permutation_importance(clf, X[b], y[b], n_repeats=2, random_state=ctx.seed,
                                                   scoring="roc_auc").importances_mean)
        auc = float(np.mean(aucs))
        imp = np.mean(imps, axis=0)
        top = [(enc.columns[i], float(imp[i])) for i in np.argsort(-imp)[:5] if imp[i] > 0]
        return self.result(1 - (2 * max(auc, 0.5) - 1), {"auc": auc, "giveaway_columns": top},
                           note="a perfect copy also scores 1: read next to the distance and attack metrics")
