"""CTGAN and TVAE (Xu et al., NeurIPS 2019) through the ``ctgan`` package."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..encoding import add_missing_indicators, restore_missing
from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator


class _CTGANBase(Generator):
    requires = ("ctgan",)
    install_hint = "pip install 'syntheval[ctgan]'"
    _cls_name = ""

    def __init__(self, seed: int = 0, epochs: int = 100, batch_size: int = 500, **params):
        super().__init__(seed, epochs=epochs, batch_size=batch_size, **params)
        self.epochs, self.batch_size = epochs, batch_size

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        import ctgan
        import torch

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        work, self._miss = add_missing_indicators(df, meta)
        discrete = [c for c in work.columns if c in meta.categorical or c.endswith("__isna")]
        for c in discrete:
            work[c] = work[c].astype(object).where(work[c].notna(), "__missing__").astype(str)
        bs = min(self.batch_size, max(10, (len(work) // 10) * 10))
        kw = {**self.params, "epochs": self.epochs, "batch_size": bs}
        if self._cls_name == "CTGAN":
            kw["pac"] = 1 if bs % 10 else kw.get("pac", 10)
        self._model = getattr(ctgan, self._cls_name)(**kw)
        self._model.fit(work, discrete_columns=discrete)

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        import torch

        torch.manual_seed(seed)
        out = self._model.sample(n)
        out = out.replace("__missing__", np.nan)
        return restore_missing(out, self._miss)


@register_generator("ctgan")
class CTGANGenerator(_CTGANBase):
    description = "CTGAN: conditional GAN with mode-specific normalisation and training-by-sampling."
    _cls_name = "CTGAN"


@register_generator("tvae")
class TVAEGenerator(_CTGANBase):
    description = "TVAE: variational autoencoder for tabular data (same preprocessing as CTGAN)."
    _cls_name = "TVAE"
