"""Real-photo golden end-to-end test (KiloCode Workstream B).

Runs actual South Building photographs through the live API:
    real photos -> ingestion -> real COLMAP reconstruction -> WorldIR ->
    WorldStore persistence -> version -> GLB export -> GLB validation.

Nothing is mocked. Where optional real engines (e.g. dense perception models)
cannot be downloaded in an offline environment, the pipeline honestly reports
a degraded ("partial") status; this test still validates that the artifacts
that *were* produced (WorldIR entities + exported mesh) are real and
non-empty, and fails only when the pipeline produces *nothing* verifiable.

Run:
    python -m pytest -q tests/integration/test_golden_e2e_real_photos.py
"""

from __future__ import annotations

import time

import pytest

from tests.gltf_validation import validate_glb
from tests.integration.test_progressive_product_journey import IMGS, SIX, _OK, app_client

pytest.importorskip("fastapi")
pytestmark = [
    pytest.mark.slow,
    pytest.mark.e2e,
    # South Building: 32 real photographs. If the dataset is absent we cannot
    # run a real-photo golden test at all.
    pytest.mark.skipif(len(IMGS) < 25, reason="BLOCKED: South Building dataset not present"),
]


def _wait_job(c, job_id: str, timeout: float = 1500.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "partial", "failed", "cancelled"):
            return j
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


def test_real_photos_produce_real_worldir_and_export(tmp_path):
    """Golden loop: real photos -> real WorldIR -> real GLB export.

    The job may complete as "succeeded" (all engines available) or "partial"
    (optional engines missing offline). Both are honest outcomes. What must
    hold in either case: the pipeline produced a WorldIR with entities and an
    exportable GLB that validates and carries real geometry.
    """
    with app_client(tmp_path) as c:
        body = c.post(
            "/api/reconstructions",
            files=[("files", (p.name, p.read_bytes(), "image/jpeg")) for p in SIX],
        )
        assert body.status_code == 202, body.text
        body = body.json()
        wid = body["world_id"]
        job = _wait_job(c, body["job_id"])

        # Honest status reporting: never claim "succeeded" when degraded.
        assert job["status"] in ("succeeded", "partial", "failed"), job
        assert job["status"] != "failed", f"job failed: {job.get('error')}"

        # 1. WorldIR is produced with real entities.
        world = c.get(f"/api/worlds/{wid}/worldir").json()
        assert world["entities"], "reconstruction produced no entities"
        assert len(world["entities"]) >= 1, "no entities in WorldIR"

        # 2. GLB export produces a real, valid mesh that carries geometry.
        r = c.post(f"/api/worlds/{wid}/export", json={"format": "glb"})
        assert r.status_code == 200, r.text
        exp = r.json()
        glb = c.get(exp["download_url"]).content
        assert len(glb) > 100, "exported GLB is empty or near-empty"

        summary = validate_glb(glb)
        assert exp["entities_exported"], f"nothing exported; skipped: {exp.get('skip_reasons')}"
        assert set(exp["entities_exported"]) <= set(world["entities"]), (
            "exported entities not a subset of world entities"
        )
        assert summary["vertices"] > 100, f"GLB has {summary['vertices']} vertices (no real geometry)"
        assert summary["meshes"] >= 1, f"GLB has {summary['meshes']} meshes (no real mesh)"

        print(
            f"\nREAL GOLDEN E2E: status={job['status']}, "
            f"{len(world['entities'])} entities, {len(glb)} bytes GLB, "
            f"{summary['vertices']} vertices, {summary['meshes']} meshes, "
            f"{len(exp['entities_exported'])} of {len(world['entities'])} entities exported"
        )