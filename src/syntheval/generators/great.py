"""GReaT (Borisov et al., ICLR 2023): fine-tune a language model on rows written as text.

Uses the ``be_great`` package. The default backbone is a small model so the harness runs on a laptop;
pass ``llm="gpt2"`` or a larger model for real use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..encoding import add_missing_indicators, restore_missing
from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator


@register_generator("great")
class GReaTGenerator(Generator):
    requires = ("be_great",)
    install_hint = "pip install 'syntheval[great]'"
    description = "GReaT: a fine-tuned language model that writes rows as text. Slow, no DP."

    def __init__(self, seed: int = 0, llm: str = "distilgpt2", epochs: int = 3, batch_size: int = 32,
                 max_length: int = 400, **params):
        super().__init__(seed, llm=llm, epochs=epochs, batch_size=batch_size, max_length=max_length, **params)
        self.llm, self.epochs, self.batch_size, self.max_length = llm, epochs, batch_size, max_length

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        import tempfile

        from be_great import GReaT

        work, self._miss = add_missing_indicators(df, meta)
        for c in work.columns:
            if c in meta.categorical or c.endswith("__isna"):
                work[c] = work[c].astype(object).where(work[c].notna(), "missing").astype(str)
        self._cols = list(work.columns)
        with tempfile.TemporaryDirectory() as tmp:
            extra = {k: v for k, v in self.params.items()
                     if k not in {"llm", "epochs", "batch_size", "max_length", "guided_sampling", "temperature"}}
            extra.setdefault("save_steps", 10_000_000)
            self._model = GReaT(llm=self.llm, experiment_dir=tmp, epochs=self.epochs,
                                batch_size=self.batch_size, report_to=[], **extra)
            self._model.fit(work)

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        import torch

        torch.manual_seed(seed)
        kw = dict(max_length=self.max_length, k=min(50, n), temperature=self.params.get("temperature", 0.7))
        out = self._model.sample(n, guided_sampling=self.params.get("guided_sampling", False), **kw)
        if len(out) < n:        # an under-trained model writes rows that cannot be parsed; fall back to guided decoding
            out = self._model.sample(n, guided_sampling=True, **kw)
        if len(out) == 0:
            raise RuntimeError("GReaT produced no parseable rows: train for more epochs or use a larger max_length")
        out = out.replace("missing", np.nan)
        return restore_missing(out, self._miss)
