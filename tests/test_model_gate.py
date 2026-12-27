"""engine.hardware.model_gate and the model downloader. No network, no weights."""

from __future__ import annotations

import io
import json

import pytest

from engine.hardware import model_gate
from perception import model_acquisition, model_registry


@pytest.fixture
def bench(tmp_path, monkeypatch):
    def write(vram_mb=6141, ram_mb=16000):
        path = tmp_path / "benchmark.json"
        path.write_text(json.dumps({"vram_mb": vram_mb, "ram_mb": ram_mb, "gpu_name": "test"}), encoding="utf-8")
        monkeypatch.setenv("REALITY_BENCHMARK_PATH", str(path))

    monkeypatch.delenv("REALITY_DEV_MODE", raising=False)
    return write


def test_gate_follows_memory_licence_and_dev_mode(bench, monkeypatch):
    bench(vram_mb=2000)
    assert model_gate.refusal("depth_anything_v2") is None
    assert "VRAM" in model_gate.refusal("grounding_dino_tiny")
    assert "licence" in model_gate.refusal("mast3r_vitlarge")
    assert "licence" in model_gate.refusal("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    assert "registry" in model_gate.refusal("someone/unknown-model")
    with pytest.raises(model_gate.ModelNotAllowed):
        model_gate.require_allowed("mast3r_vitlarge")
    monkeypatch.setenv("REALITY_DEV_MODE", "1")
    assert model_gate.refusal("mast3r_vitlarge") is None


def test_gate_refuses_a_checkpoint_whose_sha256_does_not_match(bench, tmp_path, monkeypatch):
    import dataclasses
    import hashlib

    bench()
    weights = tmp_path / "zz_hash_model.pth"
    weights.write_bytes(b"not the declared weights")
    declared = dataclasses.replace(
        model_registry.DECLARED["sam_vit_b"],
        checkpoint=weights,
        sha256="0" * 64,
        vram_need_mb=100,
        ram_need_mb=100,
    )
    monkeypatch.setitem(model_registry.DECLARED, "zz_hash_model", declared)
    assert "sha256" in model_gate.refusal("zz_hash_model")
    monkeypatch.setitem(
        model_registry.DECLARED,
        "zz_hash_model",
        dataclasses.replace(declared, sha256=hashlib.sha256(weights.read_bytes()).hexdigest()),
    )
    assert model_gate.refusal("zz_hash_model") is None


def test_no_saved_benchmark_gates_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("REALITY_DEV_MODE", raising=False)
    monkeypatch.setenv("REALITY_BENCHMARK_PATH", str(tmp_path / "none.json"))
    assert model_gate.refusal("mast3r_vitlarge") is None


def test_loader_refuses_a_disallowed_model(bench):
    bench(vram_mb=100)
    from perception.instances.dinov2_hf import Dinov2Embedder, Dinov2Unavailable

    with pytest.raises(Dinov2Unavailable, match="not allowed on this machine"):
        Dinov2Embedder()._load()


def test_stack_takes_the_best_allowed_and_downloaded(bench, monkeypatch):
    bench()
    have = {"depth_anything_v2", "midas_dpt_hybrid", "maskrcnn_resnet50_fpn"}
    monkeypatch.setattr(model_gate, "_downloaded", have.__contains__)
    stack = model_gate.select_stack()
    assert stack["depth"]["model"] == "depth_anything_v2"
    assert stack["detection"] == {"model": "maskrcnn_resnet50_fpn", "passed_over": {"grounding_dino_tiny": "not downloaded"}}
    assert stack["layout_depth"]["model"] is None  # undeclared licence


def test_download_confirm_must_match(bench, monkeypatch):
    bench()
    monkeypatch.setattr(model_gate, "status", lambda: {"pending_mb": 10, "models": []})
    with pytest.raises(RuntimeError, match="confirm again"):
        model_gate.start_download(9)


class _Resp(io.BytesIO):
    def __init__(self, body, status, length):
        super().__init__(body)
        self.status, self.headers = status, {"Content-Length": str(length)}


def test_fetch_resumes_and_checks_the_hash(tmp_path):
    dest = tmp_path / "w.pt"
    (tmp_path / "w.pt.part").write_bytes(b"abc")

    def opener(request, timeout):
        assert request.headers["Range"] == "bytes=3-"
        return _Resp(b"def", 206, 3)

    model_acquisition.fetch_file("https://x/w.pt", dest, opener=opener)
    assert dest.read_bytes() == b"abcdef"
    bad = tmp_path / "bad.pt"
    with pytest.raises(model_acquisition.ModelAcquisitionError, match="sha256"):
        model_acquisition.fetch_file("https://x/bad.pt", bad, "0" * 64, lambda r, timeout: _Resp(b"xx", 200, 2))
    assert not bad.exists()
    with pytest.raises(model_acquisition.ModelAcquisitionError, match="incomplete"):
        model_acquisition.fetch_file("https://x/bad.pt", bad, opener=lambda r, timeout: _Resp(b"x", 200, 5))


def test_every_entry_has_a_download_route_and_declared_needs():
    for name, spec in model_registry.DECLARED.items():
        assert spec.vram_need_mb is not None and spec.ram_need_mb is not None, name
        if spec.checkpoint is not None and not spec.source.startswith("huggingface:"):
            assert model_acquisition.weight_url(spec), name
    assert model_acquisition.download_model("heuristic_depth_prior")["status"] == "skipped"
    assert model_gate.WIRED <= set(model_registry.DECLARED)
