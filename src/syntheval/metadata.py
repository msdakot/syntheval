"""Metadata: what the columns are, what the target is, and what counts as a rare slice."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NUMERIC = "numeric"
CATEGORICAL = "categorical"


@dataclass
class SliceSpec:
    """The rare slice, written by the user.

    Give either ``query`` (a pandas ``DataFrame.query`` string, e.g. ``"is_fraud == 1"``) or
    ``column`` + ``max_frequency`` (every category of ``column`` rarer than the threshold).
    """

    name: str = "rare_slice"
    query: str | None = None
    column: str | None = None
    max_frequency: float = 0.02

    def mask(self, df: pd.DataFrame, reference: pd.DataFrame | None = None) -> np.ndarray:
        if self.query:
            sel = df.query(self.query, engine="python").index
            return df.index.isin(sel)
        if self.column:
            ref = reference if reference is not None else df
            freq = ref[self.column].value_counts(normalize=True, dropna=False)
            rare = set(freq[freq < self.max_frequency].index)
            return df[self.column].isin(rare).to_numpy()
        raise ValueError("SliceSpec needs either 'query' or 'column'")


@dataclass
class Metadata:
    columns: dict[str, str]                      # column -> "numeric" | "categorical"
    target: str | None = None
    task: str | None = None                      # "classification" | "regression" | None
    slice: SliceSpec | None = None
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)  # public numeric ranges
    id_columns: list[str] = field(default_factory=list)

    # ----- convenience -------------------------------------------------
    @property
    def numeric(self) -> list[str]:
        return [c for c, t in self.columns.items() if t == NUMERIC]

    @property
    def categorical(self) -> list[str]:
        return [c for c, t in self.columns.items() if t == CATEGORICAL]

    @property
    def names(self) -> list[str]:
        return list(self.columns)

    def without(self, *cols: str) -> "Metadata":
        """The same metadata with some columns removed (e.g. the target, when building features)."""
        return Metadata(
            columns={c: t for c, t in self.columns.items() if c not in cols},
            target=None if self.target in cols else self.target, task=self.task, slice=self.slice,
            bounds={c: b for c, b in self.bounds.items() if c not in cols},
        )

    def validate(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise ValueError(f"columns in metadata but not in data: {missing}")
        if self.target and self.target not in self.columns:
            raise ValueError(f"target '{self.target}' is not a modelled column")
        for c in self.numeric:
            if not pd.api.types.is_numeric_dtype(df[c]):
                raise ValueError(f"column '{c}' is declared numeric but has dtype {df[c].dtype}")

    def slice_mask(self, df: pd.DataFrame, reference: pd.DataFrame | None = None) -> np.ndarray | None:
        return None if self.slice is None else self.slice.mask(df, reference)

    # ----- (de)serialisation ---------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"columns": self.columns}
        if self.target:
            d["target"] = self.target
        if self.task:
            d["task"] = self.task
        if self.slice:
            d["slice"] = {k: v for k, v in vars(self.slice).items() if v is not None}
        if self.bounds:
            d["bounds"] = {k: list(v) for k, v in self.bounds.items()}
        if self.id_columns:
            d["id_columns"] = self.id_columns
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Metadata":
        sl = d.get("slice")
        return cls(
            columns=dict(d["columns"]),
            target=d.get("target"),
            task=d.get("task"),
            slice=SliceSpec(**sl) if sl else None,
            bounds={k: (float(v[0]), float(v[1])) for k, v in (d.get("bounds") or {}).items()},
            id_columns=list(d.get("id_columns") or []),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Metadata":
        path = Path(path)
        text = path.read_text()
        if path.suffix in {".yaml", ".yml"}:
            import yaml

            return cls.from_dict(yaml.safe_load(text))
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


def infer_metadata(
    df: pd.DataFrame,
    target: str | None = None,
    slice: SliceSpec | None = None,
    max_categories_for_int: int = 15,
) -> Metadata:
    """Best-effort metadata for a dataframe. Check the result: inference is a convenience."""
    cols: dict[str, str] = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            cols[c] = CATEGORICAL
        elif pd.api.types.is_integer_dtype(s) and s.nunique(dropna=True) <= max_categories_for_int:
            cols[c] = CATEGORICAL
        else:
            cols[c] = NUMERIC
    task = None
    if target is not None:
        task = "classification" if cols[target] == CATEGORICAL else "regression"
    return Metadata(columns=cols, target=target, task=task, slice=slice)
