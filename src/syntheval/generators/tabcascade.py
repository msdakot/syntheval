"""TabCascade (Mueller, Gruber, Fok; ICML 2026): cascaded flow matching for mixed-type tabular data.

The research code is not on PyPI. On first use the adapter downloads it into ``~/.cache/syntheval`` at a pinned
commit (set ``SYNTHEVAL_NO_FETCH=1`` to forbid that, or point ``TABCASCADE_HOME`` / ``repo_path`` at your own clone).

Numeric columns are quantile-transformed to normal scores; categorical columns become integer codes. Missing numeric
values are passed through as NaN, which TabCascade models explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator
from ._external import add_to_path, ensure_repo, fetch_allowed, locate_repo, module_available

REPO_URL = "https://github.com/muellermarkus/tabcascade"
REPO_COMMIT = "a113286cf4d2b8a9ca8eb49afbd7b6764efe216b"     # the commit this adapter was tested against

_MISSING = "__missing__"


@register_generator("tabcascade")
class TabCascadeGenerator(Generator):
    description = "TabCascade: cascaded flow matching with explicit missing-value states. Needs a local clone."
    install_hint = "downloaded on first use; or git clone it and set TABCASCADE_HOME"

    def __init__(self, seed: int = 0, repo_path: str | None = None, steps: int = 3000,
                 generation_steps: int = 100, **params):
        super().__init__(seed, repo_path=repo_path, steps=steps, generation_steps=generation_steps, **params)
        self.repo_path, self.steps, self.generation_steps = repo_path, steps, generation_steps

    @classmethod
    def check_available(cls) -> tuple[bool, str]:
        return cls._check(None)

    @classmethod
    def _check(cls, repo_path):
        miss = [m for m in ("torch", "omegaconf", "einops", "torch_ema", "tqdm") if not module_available(m)]
        if miss:
            return False, "missing " + ", ".join(miss) + " (pip install syntheval)"
        if locate_repo("TABCASCADE_HOME", "model/tabcascade.py", repo_path, "tabcascade") is None and not fetch_allowed():
            return False, f"not downloaded and downloads are off ({cls.install_hint})"
        return True, "ok"

    def _availability(self):
        return self._check(self.repo_path)

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        import os

        import torch
        from omegaconf import OmegaConf
        from sklearn.preprocessing import QuantileTransformer

        repo = ensure_repo("tabcascade", REPO_URL, REPO_COMMIT, "TABCASCADE_HOME", "model/tabcascade.py",
                           self.repo_path)
        add_to_path(repo)
        from model.tabcascade import TabCascade  # type: ignore

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        cfg = OmegaConf.load(repo / "model" / "config.yaml")
        cfg.lowres.training.num_steps_train = int(self.steps)
        cfg.lowres.training.num_steps_warmup = min(1000, max(int(self.steps) // 10, 1))
        cfg.lowres.model.generation_steps = int(self.generation_steps)
        cfg.highres.model.generation_steps = int(self.generation_steps)
        cfg.data.batch_size = min(int(cfg.data.batch_size), len(df))
        self._cfg = cfg
        self._num, self._cat = meta.numeric, meta.categorical
        self._levels = {}
        cols = []
        for c in self._cat:
            s = df[c].astype(object).where(df[c].notna(), _MISSING).astype(str)
            self._levels[c] = sorted(s.unique())
            cols.append(s.map({v: i for i, v in enumerate(self._levels[c])}).to_numpy())
        x_cat = torch.tensor(np.column_stack(cols) if cols else np.zeros((len(df), 0)), dtype=torch.long)
        self._qt = QuantileTransformer(n_quantiles=min(1000, len(df)), output_distribution="normal",
                                       subsample=len(df), random_state=self.seed)
        x_num = self._qt.fit_transform(df[self._num].to_numpy(dtype=float))
        x_num = torch.tensor(x_num, dtype=torch.float32)
        self._model = TabCascade(cfg, self.seed)
        if not self.params.get("verbose"):
            os.environ.setdefault("TQDM_DISABLE", "1")      # TabCascade draws a progress bar per run
        self._model.train(x_cat, x_num)
        self._raw = df[self._num]

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        self._model.seed = seed
        x_cat, x_num = self._model.sample(n)
        out: dict[str, np.ndarray] = {}
        x_num = np.asarray(x_num, dtype=float)
        nan = np.isnan(x_num)
        inv = self._qt.inverse_transform(np.where(nan, 0.0, x_num))
        inv[nan] = np.nan
        for j, c in enumerate(self._num):
            out[c] = inv[:, j]
        for j, c in enumerate(self._cat):
            lv = np.asarray(self._levels[c], dtype=object)
            v = lv[np.clip(np.asarray(x_cat)[:, j].astype(int), 0, len(lv) - 1)]
            out[c] = np.where(v == _MISSING, None, v)
        return pd.DataFrame(out)
