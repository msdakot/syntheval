"""Stages 1 and 2: ingest data and metadata, then split off a real holdout."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .metadata import Metadata, infer_metadata


@dataclass
class Splits:
    train: pd.DataFrame
    holdout: pd.DataFrame
    meta: Metadata


def load_table(path: str | Path, metadata: str | Path | Metadata | None = None,
               target: str | None = None) -> tuple[pd.DataFrame, Metadata]:
    """Read a CSV or Parquet file plus its metadata (file, object, or inferred)."""
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix in {".parquet", ".pq"} else pd.read_csv(path)
    if isinstance(metadata, Metadata):
        meta = metadata
    elif metadata is not None:
        meta = Metadata.load(metadata)
    else:
        meta = infer_metadata(df, target=target)
    return prepare(df, meta)


def prepare(df: pd.DataFrame, meta: Metadata) -> tuple[pd.DataFrame, Metadata]:
    """Keep only modelled columns (drop id columns) and validate."""
    keep = [c for c in meta.columns if c not in meta.id_columns]
    meta = Metadata(
        columns={c: meta.columns[c] for c in keep},
        target=meta.target, task=meta.task, slice=meta.slice,
        bounds=meta.bounds, id_columns=[],
    )
    df = df[keep].reset_index(drop=True)
    meta.validate(df)
    if meta.target and meta.task is None:
        meta.task = "classification" if meta.columns[meta.target] == "categorical" else "regression"
    return df, meta


def make_splits(df: pd.DataFrame, meta: Metadata, holdout_fraction: float = 0.5,
                seed: int = 0) -> Splits:
    """Train / real-holdout split. The generator only ever sees ``train``.

    The split is stratified on the target (if categorical) so the holdout keeps the class balance,
    and on membership of the rare slice (if defined) so the slice exists on both sides.
    """
    strat = None
    parts = []
    if meta.target and meta.columns[meta.target] == "categorical":
        parts.append(df[meta.target].astype(str))
    sl = meta.slice_mask(df)
    if sl is not None:
        parts.append(pd.Series(sl.astype(int).astype(str), index=df.index))
    if parts:
        strat = parts[0]
        for p in parts[1:]:
            strat = strat + "|" + p
        if strat.value_counts().min() < 2:
            strat = None
    tr, ho = train_test_split(df, test_size=holdout_fraction, random_state=seed, stratify=strat)
    return Splits(tr.reset_index(drop=True), ho.reset_index(drop=True), meta)
