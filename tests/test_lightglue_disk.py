"""Contract and real-inference checks for the Apache-2.0 DISK + LightGlue engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.multiengine.adapters import discover_dropins
from engine.multiengine.adapters.lightglue_disk import ENGINE_ADAPTER, ENGINE_SPEC
from engine.multiengine.contract import Device, EngineError, EngineErrorKind, EngineRequest
from engine.multiengine.disk_lightglue import COMMERCIAL_OK, LICENCE, REPO, REVISION, probe

pytestmark = [pytest.mark.requires("dataset:south_building")]

IMAGE_A = Path("datasets/south_building/images/P1180141.JPG")
IMAGE_B = Path("datasets/south_building/images/P1180145.JPG")


def test_spec_is_registered_as_a_dropin_with_real_licence():
    dropins = discover_dropins()
    assert "lightglue_disk" in dropins
    assert dropins["lightglue_disk"][0] is ENGINE_SPEC
    assert LICENCE == "apache-2.0" and COMMERCIAL_OK is True
    assert REVISION == "2df49cd2b07eda0b72cf62a56ece8b5cf0fff02e"
    assert REPO == "ETH-CVG/lightglue_disk"
    assert ENGINE_SPEC.commercial_ok is True


def test_availability_probe_reports_the_pinned_checkpoint_hash():
    availability = probe()
    if not availability.ok:
        pytest.skip(f"pinned checkpoint unavailable: {availability.reason}")
    assert any(e.startswith("sha256=") and len(e) == 71 for e in availability.evidence)


def test_input_and_lifecycle_contract():
    adapter = ENGINE_ADAPTER(ENGINE_SPEC)
    with pytest.raises(EngineError) as exc:
        adapter.validate_input(EngineRequest(sources=(str(IMAGE_A),)))
    assert exc.value.kind is EngineErrorKind.INVALID_INPUT
    with pytest.raises(EngineError) as exc:
        adapter.validate_input(EngineRequest(sources=(str(IMAGE_A), "does_not_exist.jpg")))
    assert exc.value.kind is EngineErrorKind.INVALID_INPUT
    with pytest.raises(EngineError) as exc:
        adapter.infer(EngineRequest(sources=(str(IMAGE_A), str(IMAGE_B))))
    assert exc.value.kind is EngineErrorKind.MODEL_ERROR


def test_real_inference_on_south_building_pair():
    """Real CUDA inference, one model at a time; skipped honestly when the GPU lock is held."""
    lock = Path.home() / ".reality_engine" / "gpu.lock"
    if lock.exists():
        pytest.skip("GPU lock held by another agent")
    if not probe().ok or not (IMAGE_A.is_file() and IMAGE_B.is_file()):
        pytest.skip("pinned checkpoint or real photo missing")
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    lock.mkdir(parents=False)
    try:
        adapter = ENGINE_ADAPTER(ENGINE_SPEC)
        run = adapter.run(EngineRequest(sources=(str(IMAGE_A), str(IMAGE_B))), Device("cuda"))
        assert run.ok, run.error
        assert len(run.observations) == 1
        assert run.observations[0].confidence is None  # no fabricated confidence
        pred = run.observations[0].predicted
        assert pred["num_matches"] > 0
        assert len(pred["keypoints0"]) == pred["num_matches"]
        assert len(pred["keypoints1"]) == pred["num_matches"]
        assert len(pred["match_scores"]) == pred["num_matches"]
        assert run.usage is not None and run.usage.peak_vram_mb is not None
        record = {
            "engine_id": ENGINE_SPEC.engine_id, "revision": REVISION[:12],
            "pair": [IMAGE_A.name, IMAGE_B.name], "status": run.status.value,
            "num_matches": pred["num_matches"], "mean_match_score": pred["mean_match_score"],
            "wall_s": round(run.usage.wall_s, 3),
            "peak_vram_mb": round(run.usage.peak_vram_mb, 2),
            "confidence": None, "checkpoint_sha256": pred["checkpoint_sha256"],
        }
        out = Path("benchmarks/agent3/lightglue_disk_adapter_run.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    finally:
        lock.rmdir()
