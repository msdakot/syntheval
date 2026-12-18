"""Rare-case lens: stage 5. Check that the rare slice survived and still looks right."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..encoding import MISSING_TOKEN
from ..registry import register_metric
from .base import EvalContext, Metric, MetricResult
from .fidelity import CorrelationDelta, CramersV, KSComplement, TVDComplement, Wasserstein


def _slice_masks(ctx: EvalContext):
    sl = ctx.meta.slice
    if sl is None:
        return None
    # frequency rules are judged against the real training data, so a generator cannot move the threshold
    return (sl.mask(ctx.train, ctx.train), sl.mask(ctx.holdout, ctx.train), sl.mask(ctx.synth, ctx.train))


@register_metric("rare_retention")
class RareCaseRetention(Metric):
    pillar = "rare"
    stage = 5
    description = "How often the slice appears in synthetic versus real data, and how many of its category patterns survive."

    def compute(self, ctx: EvalContext):
        masks = _slice_masks(ctx)
        if masks is None:
            return self.result(None, note="no rare slice defined in the metadata")
        mt, _, ms = masks
        rate_r, rate_s = float(mt.mean()), float(ms.mean())
        if rate_r == 0:
            return self.result(None, note="the slice is empty in the real data")
        ratio = 1.0 if rate_s == rate_r else min(rate_s, rate_r) / max(rate_s, rate_r)
        cats = ctx.meta.categorical
        pat = None
        if cats:
            def patterns(df):
                return set(map(tuple, df[cats].astype(object).where(df[cats].notna(), MISSING_TOKEN).astype(str).to_numpy()))

            pr, ps = patterns(ctx.train[mt]), patterns(ctx.synth[ms])
            pat = len(pr & ps) / len(pr) if pr else None
        parts = [ratio] + ([pat] if pat is not None else [])
        return self.result(float(np.mean(parts)),
                           {"slice": ctx.meta.slice.name, "rate_real": rate_r, "rate_synth": rate_s,
                            "rate_ratio": ratio, "pattern_coverage": pat, "real_slice_rows": int(mt.sum()),
                            "synth_slice_rows": int(ms.sum())},
                           note="patterns are distinct combinations of the categorical columns")


@register_metric("slice_fidelity")
class SliceWiseFidelity(Metric):
    pillar = "rare"
    stage = 5
    description = "Column-wise and pair-wise fidelity computed only on the rare slice."

    def compute(self, ctx: EvalContext):
        masks = _slice_masks(ctx)
        if masks is None:
            return self.result(None, note="no rare slice defined in the metadata")
        mt, mh, ms = masks
        if mt.sum() < 5:
            return self.result(None, note="too few real slice rows")
        if ms.sum() < 5:
            return self.result(0.0, {"real_slice_rows": int(mt.sum()), "synth_slice_rows": int(ms.sum())},
                               note="the slice is (almost) absent from the synthetic data")
        sub = ctx.restrict(mt, mh, ms)
        per, details = {}, {}
        for cls in (KSComplement, TVDComplement, Wasserstein, CorrelationDelta, CramersV):
            r = cls().compute(sub)
            if r.value is not None:
                per[r.name] = r.value
            details[r.name] = r.value
        value = float(np.mean(list(per.values()))) if per else None
        return self.result(value, {"components": details, "real_slice_rows": int(mt.sum()),
                                   "synth_slice_rows": int(ms.sum())},
                           note="small slices give noisy scores; read it with the row counts")
