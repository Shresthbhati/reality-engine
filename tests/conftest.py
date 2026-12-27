"""Shared test fixtures for the whole ``tests`` tree."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _gpu_lock_in_tmp_path(tmp_path, monkeypatch):
    """Every test takes the GPU lock in its own temp folder, never the machine's ``~/.reality_engine/gpu.lock``.

    A test that runs a GPU stage (even with a fake detector) would otherwise wait on, or be blocked by, a real run
    that holds the machine's lock. A test that needs a specific lock path can still monkeypatch ``LOCK`` itself.
    """
    from engine.core import gpu_lock

    monkeypatch.setattr(gpu_lock, "LOCK", tmp_path / "gpu.lock")
