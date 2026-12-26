"""RE-SEC-000003: weights are hash-checked against the registry before they are loaded."""
import hashlib

import pytest

from perception import model_registry as mr


def test_require_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "_REGISTRY", {})
    ck = tmp_path / "w.pt"
    ck.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()

    mr.require_verified(ck)  # not registered: nothing to compare, passes
    mr.record_pretrained("m", "t", "manual", ck, sha256=good)
    mr.require_verified(ck)  # matches
    mr.record_pretrained("m", "t", "manual", ck, sha256="0" * 64)
    with pytest.raises(mr.CheckpointMismatch):
        mr.require_verified(ck)


def test_a_load_does_not_rewrite_a_declared_model(monkeypatch, tmp_path):
    """Backends record what they loaded; the declared licence, evidence identity and VRAM figure must survive it."""
    monkeypatch.setattr(mr, "_REGISTRY", dict(mr._REGISTRY))
    declared = mr.DECLARED["maskrcnn_resnet50_fpn"]
    spec = mr.record_pretrained(declared.name, "x", "torchvision", tmp_path / "w.pth", license="other")
    assert (spec.license, spec.source, spec.measured_vram_mb, spec.status) == (
        declared.license, declared.source, declared.measured_vram_mb, declared.status)
    assert spec.checkpoint == tmp_path / "w.pth"
