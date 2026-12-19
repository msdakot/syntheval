"""Helpers for adapters around research repositories that are not on PyPI.

A research repo is found in this order: an explicit ``repo_path``, an environment variable, the local cache. If it
is in none of them it is cloned once into the cache (``~/.cache/syntheval`` by default), at a pinned commit, so a run is
reproducible. Set ``SYNTHEVAL_NO_FETCH=1`` to forbid downloads, or ``SYNTHEVAL_CACHE`` to move the cache.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path


def cache_dir() -> Path:
    return Path(os.environ.get("SYNTHEVAL_CACHE", Path.home() / ".cache" / "syntheval")).expanduser()


def fetch_allowed() -> bool:
    return os.environ.get("SYNTHEVAL_NO_FETCH", "") not in {"1", "true", "yes"} and shutil.which("git") is not None


def locate_repo(env_var: str, marker: str, explicit: str | None = None, cache_name: str | None = None) -> Path | None:
    """Find an existing clone without downloading anything."""
    cands = [explicit, os.environ.get(env_var)]
    if cache_name:
        cands.append(str(cache_dir() / cache_name))
    for cand in cands:
        if cand and (Path(cand).expanduser() / marker).exists():
            return Path(cand).expanduser().resolve()
    return None


def ensure_repo(name: str, url: str, commit: str, env_var: str, marker: str, explicit: str | None = None,
                log=print) -> Path:
    """Find the repo, or clone it into the cache at ``commit``."""
    found = locate_repo(env_var, marker, explicit, name)
    if found:
        return found
    if not fetch_allowed():
        raise ImportError(f"{name} is not installed and downloads are disabled (SYNTHEVAL_NO_FETCH or no git). "
                          f"Clone {url} and set {env_var}.")
    dest = cache_dir() / name
    dest.mkdir(parents=True, exist_ok=True)
    log(f"downloading {name} ({url} @ {commit[:8]}) into {dest}")
    run = lambda *a: subprocess.run(a, cwd=dest, check=True, capture_output=True, text=True)  # noqa: E731
    try:
        run("git", "init", "-q")
        run("git", "remote", "add", "origin", url)
        run("git", "fetch", "-q", "--depth", "1", "origin", commit)
        run("git", "checkout", "-q", "FETCH_HEAD")
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(dest, ignore_errors=True)
        raise ImportError(f"could not download {name}: {exc.stderr.strip() or exc}") from exc
    return dest


def add_to_path(path: Path) -> None:
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
