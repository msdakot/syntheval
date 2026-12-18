"""The privacy request handed to a generator."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PrivacySpec:
    """(epsilon, delta)-differential privacy for the training procedure.

    ``epsilon=None`` means no formal guarantee (a non-private run, i.e. epsilon = infinity).
    """

    epsilon: float | None = None
    delta: float | None = None

    @property
    def is_private(self) -> bool:
        return self.epsilon is not None and math.isfinite(self.epsilon)

    def resolved_delta(self, n_rows: int) -> float:
        """A conventional default: delta well below 1/n."""
        return self.delta if self.delta is not None else min(1e-5, 1.0 / (10 * max(n_rows, 1)))

    def label(self) -> str:
        return f"eps={self.epsilon:g}" if self.is_private else "eps=inf"
