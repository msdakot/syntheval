"""A small simulated dataset with a planted rare slice, for tests and the quickstart notebook."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metadata import Metadata, SliceSpec


def make_transactions(n: int = 20_000, fraud_rate: float = 0.02, seed: int = 0) -> tuple[pd.DataFrame, Metadata]:
    """Card transactions. About 2% are fraud and look different from everything else:
    late hours, high amounts, young accounts. Income is missing at random depending on the channel.
    """
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < fraud_rate
    age = np.clip(rng.normal(42, 14, n), 18, 90).round().astype(int)
    tenure = np.clip(rng.gamma(2.0, 30, n) * np.where(fraud, 0.15, 1.0), 0, 400).round(1)
    hour = np.where(fraud, rng.normal(2.5, 1.5, n) % 24, rng.normal(14, 4.5, n) % 24).round(1)
    region = rng.choice(["north", "south", "east", "west"], n, p=[0.3, 0.25, 0.25, 0.2])
    channel = np.where(
        fraud,
        rng.choice(["online", "pos", "atm"], n, p=[0.85, 0.05, 0.10]),
        rng.choice(["online", "pos", "atm"], n, p=[0.45, 0.45, 0.10]),
    )
    z = rng.normal(0, 1, n)                                   # a latent "wealth" factor shared by income and amount
    log_amt = 3.6 + 0.9 * (0.6 * z + 0.8 * rng.normal(0, 1, n)) + 0.01 * (age - 42) + np.where(channel == "atm", 0.8, 0)
    amount = np.exp(log_amt + np.where(fraud, 1.6, 0)).round(2)
    income = np.clip(np.exp(10.6 + 0.5 * z) * (1 + 0.004 * (age - 42)), 8_000, 400_000).round(0)
    p_miss = np.select([channel == "online", channel == "atm"], [0.35, 0.05], default=0.08)
    income = np.where(rng.random(n) < p_miss, np.nan, income)
    df = pd.DataFrame({
        "age": age, "tenure_months": tenure, "hour": hour, "amount": amount, "income": income,
        "channel": channel, "region": region, "is_fraud": fraud.astype(int),
    })
    meta = Metadata(
        columns={"age": "numeric", "tenure_months": "numeric", "hour": "numeric", "amount": "numeric",
                 "income": "numeric", "channel": "categorical", "region": "categorical",
                 "is_fraud": "categorical"},
        target="is_fraud", task="classification",
        slice=SliceSpec(name="fraud", query="is_fraud == 1"),
        bounds={"age": (18, 90), "tenure_months": (0, 400), "hour": (0, 24),
                "amount": (0, 20_000), "income": (8_000, 400_000)},
    )
    return df, meta
