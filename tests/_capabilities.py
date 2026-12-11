"""Declared-requirement capability probes for pytest markers.

``conftest.py`` imports this module; it was missing from the repository, which
made the ENTIRE test suite fail to collect. This module implements the exact
contract conftest and ``tests/test_ci_tooling.py`` expect:

  probe(capability) -> (bool, reason)   # never guesses; missing -> (False, why)
  strict() -> bool                     # RE_STRICT_REQUIREMENTS=1 => failure not skip
  unmet(capabilities) -> list[str]     # human-readable reasons for missing caps

Capabilities:
  * module names -- importlib.util.find_spec (e.g. "torch", "numpy")
  * "colmap" -- a real executable on PATH or RE_COLMAP_BIN
  * "cuda" -- torch.cuda.is_available()
  * "dataset:<name>" -- a matching dataset directory with files
  * "hf_cache:<org/repo>" -- a local HF cache entry (no network)
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

__all__ = ["probe", "strict", "unmet"]

ROOT = Path(__file__).resolve().parents[1]


def strict() -> bool:
    return os.environ.get("RE_STRICT_REQUIREMENTS", "").strip() in ("1", "true", "yes", "on")


def _module(name: str) -> tuple[bool, str]:
    try:
        found = importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        found = False
    return (found, "" if found else f"module {name!r} not installed")


def _colmap() -> tuple[bool, str]:
    override = os.environ.get("RE_COLMAP_BIN", "").strip()
    if override:
        found = shutil.which(override) is not None or Path(override).is_file()
        return (found, "" if found else f"RE_COLMAP_BIN {override!r} not found")
    found = shutil.which("colmap") is not None
    return (found, "" if found else "colmap executable not on PATH")


def _cuda() -> tuple[bool, str]:
    try:
        import torch
        found = bool(torch.cuda.is_available())
    except Exception:
        found = False
    return (found, "" if found else "CUDA unavailable")


def _dataset(spec: str) -> tuple[bool, str]:
    import glob
    pattern = spec[len("dataset:"):]
    matches = [m for m in glob.glob(str(ROOT / pattern)) if os.path.isfile(m)] if pattern else []
    found = bool(matches)
    return (found, "" if found else f"dataset {spec!r} has no matching files")


def _hf_cache(name: str) -> tuple[bool, str]:
    repo = name[len("hf_cache:"):] if name.startswith("hf_cache:") else name
    org, _, model = repo.partition("/")
    roots = [
        Path(os.environ.get("HF_HUB_CACHE", "")) if os.environ.get("HF_HUB_CACHE") else None,
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    found = False
    for root in roots:
        if root and root.is_dir():
            found = any((root.glob(f"models--{org}--{model}")) or
                        (root.glob(f"models--{org}--{model}*")))
            if found:
                break
    return (found, "" if found else f"hf cache for {repo!r} not found locally")


def probe(capability: str) -> tuple[bool, str]:
    """Return (available, reason). Never claims a capability it cannot verify."""
    if not capability:
        return (True, "")
    if capability.startswith("dataset:"):
        return _dataset(capability)
    if capability.startswith("hf_cache:"):
        return _hf_cache(capability)
    if capability == "colmap":
        return _colmap()
    if capability == "cuda":
        return _cuda()
    return _module(capability)


def unmet(capabilities) -> list[str]:
    """Human-readable reasons for each missing capability (deduplicated)."""
    reasons: list[str] = []
    seen = set()
    for cap in capabilities:
        ok, reason = probe(cap)
        if not ok:
            msg = f"{cap}: {reason}" if reason else cap
            if msg not in seen:
                seen.add(msg)
                reasons.append(msg)
    return reasons
