"""DiffLTM (Granica; arXiv 2610.30472): continuous diffusion with learned categorical embeddings.

DiffLTM's own entry points work on named datasets, so this adapter reuses its model, preprocessor and sampler
and runs a compact training loop on a dataframe. The research code is downloaded on first use into
``~/.cache/syntheval`` at a pinned commit (``SYNTHEVAL_NO_FETCH=1`` forbids that; ``DIFFLTM_HOME`` / ``repo_path``
point at your own clone). Its pinned dependencies are not installed: only the model code is imported.

Missing numeric values are imputed by DiffLTM's preprocessor, so this adapter wraps them with an indicator column.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ..encoding import add_missing_indicators, restore_missing
from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator
from ._external import add_to_path, ensure_repo, fetch_allowed, locate_repo, module_available

REPO_URL = "https://github.com/granica-ai/DiffLTM"
REPO_COMMIT = "8b4120d521d7f4157dd2f275872483a8594e280c"     # the commit this adapter was tested against

_MODEL_CFG = dict(representation="learnt", objective="logits_ce", embedding_dim=8, backbone="mlp",
                  width=256, depth=3, conditional=False, ranges=False, linear=False, condition_dropout=0.15)


@register_generator("diffltm")
class DiffLTMGenerator(Generator):
    description = "DiffLTM: continuous diffusion with learned categorical embeddings and a cross-entropy loss."
    install_hint = "downloaded on first use; or git clone it and set DIFFLTM_HOME"

    def __init__(self, seed: int = 0, repo_path: str | None = None, epochs: int = 60, batch_size: int = 512,
                 lr: float = 3e-4, sampling_steps: int = 100, device: str | None = None, **params):
        super().__init__(seed, repo_path=repo_path, epochs=epochs, batch_size=batch_size, lr=lr,
                         sampling_steps=sampling_steps, device=device, **params)
        self.repo_path, self.epochs, self.batch_size, self.lr = repo_path, epochs, batch_size, lr
        self.sampling_steps, self.dev = sampling_steps, device

    @classmethod
    def check_available(cls) -> tuple[bool, str]:
        return cls._check(None)

    @classmethod
    def _check(cls, repo_path):
        if not module_available("torch"):
            return False, "missing torch (pip install syntheval)"
        have = module_available("diffltm") or locate_repo("DIFFLTM_HOME", "diffltm/__init__.py", repo_path, "diffltm")
        if not have and not fetch_allowed():
            return False, f"not downloaded and downloads are off ({cls.install_hint})"
        return True, "ok"

    def _availability(self):
        ok, why = self._check(self.repo_path)
        if ok and not module_available("diffltm"):
            add_to_path(ensure_repo("diffltm", REPO_URL, REPO_COMMIT, "DIFFLTM_HOME", "diffltm/__init__.py",
                                    self.repo_path))
        return ok, why

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        import torch
        from diffltm.data.core import Schema
        from diffltm.data.preprocessing import Preprocessor, imputed_frame
        from diffltm.models.model import DiffLTM

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        work, self._miss = add_missing_indicators(df, meta)
        num = list(meta.numeric)
        cat = [c for c in work.columns if c in meta.categorical or c.endswith("__isna")]
        # DiffLTM wants a target; use the user's, else the first categorical, else the first numeric.
        target = meta.target or (cat[0] if cat else num[0])
        task = "regression" if target in num else "binclass"
        integer = [c for c in num if pd.api.types.is_integer_dtype(df[c])]
        self._schema = Schema(numerical=num, categorical=cat, target=target, task=task, integer=integer)
        frame = work[num + cat].copy()
        for c in cat:
            frame[c] = frame[c].astype(object).where(frame[c].notna(), "__NA__").astype(str)
        self._pre = Preprocessor(self._schema, "quantile", self.seed).fit(frame)
        cfg = dict(_MODEL_CFG)
        cfg.update({k: v for k, v in self.params.items() if k in _MODEL_CFG})
        dev = torch.device(self.dev or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = DiffLTM(self._pre, cfg).to(dev)
        data = torch.as_tensor(self._pre.transform(imputed_frame(frame, self._schema, self._pre.fill)), device=dev)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        ema = copy.deepcopy(model.denoiser).eval()
        ema.requires_grad_(False)
        for _ in range(self.epochs):
            model.train()
            for idx in torch.randperm(len(data), device=dev).split(self.batch_size):
                opt.zero_grad(set_to_none=True)
                loss = model.loss(data[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for a, b in zip(ema.parameters(), model.denoiser.parameters()):
                        a.lerp_(b, 1 - 0.997)
        live, model.denoiser = model.denoiser, ema
        self._model, self._live = model, live
        self._model.eval()

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        from diffltm.generation.sampling import euler

        frame, _info = euler(self._model, n, seed, steps=self.sampling_steps)
        frame = frame.copy()
        for c in self._schema.categorical:
            frame[c] = frame[c].replace("__NA__", np.nan)
        return restore_missing(frame, self._miss)
