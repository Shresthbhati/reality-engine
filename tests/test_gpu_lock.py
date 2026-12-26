"""The one-GPU lock folder never outlives its block."""
import pytest

from engine.core import gpu_lock


def test_lock_is_removed_when_freeing_vram_raises(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(gpu_lock, "LOCK", lock)

    def boom():
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(gpu_lock, "release_vram", boom)
    with pytest.raises(RuntimeError, match="CUDA error"), gpu_lock.gpu_lock():
        pass
    assert not lock.exists()
