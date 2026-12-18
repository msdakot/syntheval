"""Data privacy: does the synthetic data leak the people it was made from?

None of these is a guarantee. Distance checks and attacks can show leakage; only differentially private training
bounds it. ``differential_privacy`` reports what the generator was trained under, it does not measure anything.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors

from ..encoding import DenseEncoder
from ..registry import register_metric
from .base import EvalContext, Metric


def _prepare(ctx: EvalContext):
    """Equal-size, encoded samples of train, holdout and synthetic rows."""
    if "priv_enc" in ctx.cache:
        return ctx.cache["priv_enc"]
    enc = DenseEncoder(ctx.meta).fit(ctx.train)
    holdout, synth = ctx.holdout, ctx.synth
    if ctx.is_reference:            # the "synthetic" rows must not also be the non-members
        half = len(holdout) // 2
        holdout, synth = ctx.holdout.iloc[half:], ctx.holdout.iloc[:half]
    m = min(len(ctx.train), len(holdout), ctx.max_rows)
    T = enc.transform(ctx.sample(ctx.train, m, 11))
    H = enc.transform(ctx.sample(holdout, m, 12))
    S = enc.transform(ctx.sample(synth, ctx.max_rows, 13))
    ctx.cache["priv_enc"] = (T, H, S)
    return T, H, S


@register_metric("dcr_holdout")
class DistanceToClosestRecord(Metric):
    pillar = "privacy"
    description = "Are synthetic rows closer to training rows than to unseen real rows? 50/50 is what a fair generator gives."

    def compute(self, ctx: EvalContext):
        T, H, S = _prepare(ctx)
        if len(S) < 5:
            return self.result(0.0, note="too few synthetic rows")
        dt = NearestNeighbors(n_neighbors=1).fit(T).kneighbors(S)[0][:, 0]
        dh = NearestNeighbors(n_neighbors=1).fit(H).kneighbors(S)[0][:, 0]
        share_train = float((dt < dh).mean() + 0.5 * (dt == dh).mean())
        return self.result(min(1.0, 2 * (1 - share_train)),
                           {"share_closer_to_train": share_train, "median_dcr_train": float(np.median(dt)),
                            "median_dcr_holdout": float(np.median(dh))},
                           note="a similarity check on the output, not an attack and not a guarantee")


@register_metric("authenticity")
class Authenticity(Metric):
    pillar = "privacy"
    description = "Share of synthetic rows further from their nearest training row than that row is from its own neighbours (rescaled so unseen real data scores about 1)."

    def compute(self, ctx: EvalContext):
        T, H, S = _prepare(ctx)
        if len(S) < 5:
            return self.result(0.0, note="too few synthetic rows")
        nn = NearestNeighbors(n_neighbors=2).fit(T)
        d_tt = nn.kneighbors(T)[0][:, 1]                    # each training row's nearest *other* training row
        d_st, idx = NearestNeighbors(n_neighbors=1).fit(T).kneighbors(S)
        authentic = d_st[:, 0] > d_tt[idx[:, 0]]
        share = float(authentic.mean())
        # fresh real rows land at about 0.5 by construction, so the score is rescaled: 1 = as far from the
        # training rows as unseen real data is, 0 = every row sits closer to a training row than its neighbours do.
        return self.result(min(1.0, 2 * share), {"authentic_share": share},
                           note="identity embedding; distance-based, so near-copies of rare rows can slip through")


@register_metric("membership_inference")
class MembershipInference(Metric):
    pillar = "privacy"
    description = "A classifier tries to tell training rows from unseen rows using their distances to the synthetic data."

    def compute(self, ctx: EvalContext):
        T, H, S = _prepare(ctx)
        if len(S) < 20 or len(T) < 40:
            return self.result(None, note="too few rows for an attack")
        k = min(5, len(S))
        nn = NearestNeighbors(n_neighbors=k).fit(S)
        F = np.vstack([nn.kneighbors(T)[0], nn.kneighbors(H)[0]])
        F = np.hstack([F, np.log1p(F)])
        y = np.r_[np.ones(len(T)), np.zeros(len(H))].astype(int)
        clf = HistGradientBoostingClassifier(max_iter=60, random_state=ctx.seed)
        p = cross_val_predict(clf, F, y, cv=5, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        advantage = max(0.0, 2 * auc - 1)
        return self.result(1 - advantage,
                           {"attack_auc": auc, "advantage": advantage,
                            "tpr_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
                            "tpr_at_10pct_fpr": float(np.interp(0.10, fpr, tpr)),
                            "members": int(len(T)), "non_members": int(len(H))},
                           note="a weak attack gives false comfort; this one uses distance features only")


@register_metric("differential_privacy")
class DifferentialPrivacy(Metric):
    pillar = "privacy"
    description = "The (epsilon, delta) the generator was trained under. Reported, not measured from the output."

    def compute(self, ctx: EvalContext):
        eps, delta = ctx.privacy.epsilon, ctx.privacy.delta
        details = {"target_epsilon": eps, "target_delta": delta, "achieved_epsilon": ctx.achieved_epsilon,
                   "formal_guarantee": ctx.privacy.is_private}
        note = ("trained with differential privacy" if ctx.privacy.is_private
                else "no formal guarantee (epsilon = infinity)")
        r = self.result(None, details, note)
        return r
