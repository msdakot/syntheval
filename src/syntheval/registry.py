"""A tiny plugin registry.

Everything pluggable in syntheval (generators, metrics) lives in a ``Registry``.
Built-ins register themselves with a decorator; third-party packages register
through Python entry points, so adding a generator never requires editing this repo.
"""
from __future__ import annotations

from importlib import metadata
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str, entry_point_group: str):
        self.kind = kind
        self.group = entry_point_group
        self._items: dict[str, type] = {}
        self._entry_points_loaded = False

    def register(self, name: str) -> Callable[[type], type]:
        def deco(cls: type) -> type:
            if name in self._items and self._items[name] is not cls:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            cls.name = name  # type: ignore[attr-defined]
            self._items[name] = cls
            return cls

        return deco

    def _load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        try:
            eps = metadata.entry_points()
            group = eps.select(group=self.group) if hasattr(eps, "select") else eps.get(self.group, [])
        except Exception:  # pragma: no cover - metadata problems must not break the harness
            return
        for ep in group:
            try:
                cls = ep.load()
            except Exception as exc:  # a broken plugin should not take the others down
                import warnings

                warnings.warn(f"could not load {self.kind} plugin '{ep.name}': {exc}")
                continue
            self._items.setdefault(ep.name, cls)
            if not getattr(cls, "name", None):
                cls.name = ep.name

    def get(self, name: str) -> type:
        self._load_entry_points()
        if name not in self._items:
            known = ", ".join(sorted(self._items)) or "none"
            raise KeyError(f"unknown {self.kind} '{name}'. Registered: {known}")
        return self._items[name]

    def names(self) -> list[str]:
        self._load_entry_points()
        return sorted(self._items)

    def items(self) -> dict[str, type]:
        self._load_entry_points()
        return dict(self._items)


generators: Registry = Registry("generator", "syntheval.generators")
metrics: Registry = Registry("metric", "syntheval.metrics")

register_generator = generators.register
register_metric = metrics.register


def get_generator(name: str) -> type:
    return generators.get(name)


def get_metric(name: str) -> type:
    return metrics.get(name)
