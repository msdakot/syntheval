"""The generator plugin interface.

To add a generator, subclass :class:`Generator`, implement ``_fit`` and ``_sample``, and register it::

    from syntheval import Generator, register_generator

    @register_generator("my_generator")
    class MyGenerator(Generator):
        def _fit(self, df, meta, privacy): ...
        def _sample(self, n, seed): ...

Heavy dependencies must be imported inside ``_fit``/``_sample`` (or in ``check_available``) so that
``import syntheval`` stays light and a missing optional package only disables the plugin that needs it.
"""
from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from typing import ClassVar

import pandas as pd

from ..encoding import match_dtypes
from ..metadata import Metadata
from ..privacy import PrivacySpec


class Generator(ABC):
    name: ClassVar[str] = ""
    #: True when the plugin can train with a formal (epsilon, delta) guarantee.
    supports_dp: ClassVar[bool] = False
    #: python modules that must be importable; used for availability checks.
    requires: ClassVar[tuple[str, ...]] = ()
    #: shown to the user when ``requires`` are missing.
    install_hint: ClassVar[str] = ""
    description: ClassVar[str] = ""

    def __init__(self, seed: int = 0, **params):
        self.seed = seed
        self.params = params
        self._real: pd.DataFrame | None = None
        self.meta: Metadata | None = None
        self.privacy: PrivacySpec = PrivacySpec()
        self.achieved_epsilon: float | None = None   # filled by DP generators

    # ---- availability --------------------------------------------------
    @classmethod
    def check_available(cls) -> tuple[bool, str]:
        missing = [m for m in cls.requires if importlib.util.find_spec(m.split(".")[0]) is None]
        if missing:
            hint = cls.install_hint or f"pip install {' '.join(missing)}"
            return False, f"missing {', '.join(missing)} ({hint})"
        return True, "ok"

    def _availability(self) -> tuple[bool, str]:
        """Instance-level check; adapters override it to honour constructor arguments such as a repo path."""
        return self.check_available()

    # ---- public API ----------------------------------------------------
    def fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec | None = None) -> "Generator":
        ok, why = self._availability()
        if not ok:
            raise ImportError(f"generator '{self.name}' is not available: {why}")
        privacy = privacy or PrivacySpec()
        if privacy.is_private and not self.supports_dp:
            raise ValueError(f"generator '{self.name}' does not support differential privacy")
        self._real, self.meta, self.privacy = df, meta, privacy
        self._fit(df.reset_index(drop=True), meta, privacy)
        return self

    def sample(self, n: int, seed: int | None = None) -> pd.DataFrame:
        if self.meta is None:
            raise RuntimeError("call fit() before sample()")
        out = self._sample(n, self.seed if seed is None else seed)
        return match_dtypes(out, self._real, self.meta)

    # ---- to implement --------------------------------------------------
    @abstractmethod
    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None: ...

    @abstractmethod
    def _sample(self, n: int, seed: int) -> pd.DataFrame: ...
