"""Helpers for adapters around research repositories that are not on PyPI."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def locate_repo(env_var: str, marker: str, explicit: str | None = None) -> Path | None:
    """Find a cloned research repo: explicit argument, then an environment variable.

    ``marker`` is a path inside the repo (e.g. ``model/tabcascade.py``) used to recognise it.
    """
    for cand in (explicit, os.environ.get(env_var)):
        if cand and (Path(cand).expanduser() / marker).exists():
            return Path(cand).expanduser().resolve()
    return None


def add_to_path(path: Path) -> None:
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
