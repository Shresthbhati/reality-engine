"""RERES platform contract: POST /api/worlds/{id}/refine is bounded, versioned, honest about engines, and tenant-scoped."""
from __future__ import annotations

import uuid

import pytest
from starlette.testclient import TestClient

from engine.quality.autonomous_correction_loop import RefinementKind
from engine.quality.refinement_engines import register_engine, unregister_engine
from world_ir.schema_v1 import Entity, EntityType
from world_ir.world_v1 import WorldIR


async def _make_world(entities: dict[str, dict], team_id: str | None = "default") -> str:
    from apps.api.db import get_sessionmaker, init_db
    from apps.api.models import World, WorldVersion
    from apps.api.worldstore_service import get_store

    world_id = f"wld_refine_{uuid.uuid4().hex[:8]}"
    w = WorldIR(id=world_id, name="Refine me")
    for eid, props in entities.items():
        w.entities[eid] = Entity(id=eid, type=EntityType.UNKNOWN, name=eid, custom_properties=props)
    sv = get_store().save_version(w, parent=None)
    await init_db()
    async with get_sessionmaker()() as session:
        session.add(World(id=world_id, name="Refine me", current_version_id=sv.version_id, status="active", team_id=team_id))
        session.add(WorldVersion(id=sv.version_id, world_id=world_id, label="v1", report={}))
        await session.commit()
    return world_id


def _head(client: TestClient, world_id: str) -> str:
    return client.get(f"/api/worlds/{world_id}").json()["current_version_id"]


@pytest.mark.asyncio
async def test_refine_commits_a_new_version_only_when_something_changed():
    from apps.api.main import app

    client = TestClient(app)
    wid = await _make_world({"sofa": {"needs_more_views": True}})
    v1 = _head(client, wid)

    first = client.post(f"/api/worlds/{wid}/refine", json={})
    assert first.status_code == 200, first.text
    body = first.json()
    assert set(body.keys()) >= {"committed", "version_id", "parent_version_id", "report"}
    assert set(body["report"].keys()) >= {
        "tasks_evaluated",
        "tasks_succeeded",
        "tasks_unavailable",
        "stop_reason",
        "iterations",
        "history",
        "engines_registered",
    }
    assert isinstance(body["report"]["history"], list)
    assert isinstance(body["report"]["engines_registered"], list)
    assert body["committed"] is True and body["parent_version_id"] == v1 and body["version_id"] != v1
    assert body["report"]["tasks_succeeded"] == 1 and body["report"]["stop_reason"] in ("empty_heap", "converged_state_unchanged")
    assert _head(client, wid) == body["version_id"]

    second = client.post(f"/api/worlds/{wid}/refine", json={})                 # nothing left to refine
    second_body = second.json()
    assert set(second_body.keys()) >= {"committed", "version_id", "report", "reason"}
    assert isinstance(second_body["reason"], str) and second_body["reason"]
    assert second_body["committed"] is False and second_body["version_id"] == body["version_id"]
    assert _head(client, wid) == body["version_id"]


@pytest.mark.asyncio
async def test_tasks_without_an_engine_are_reported_unavailable_and_commit_nothing():
    from apps.api.main import app

    client = TestClient(app)
    wid = await _make_world({"almirah": {"attributes": {"lock_type": {"value": None}}, "candidate_crops": {"lock_type": 128}}})
    v1 = _head(client, wid)

    res = client.post(f"/api/worlds/{wid}/refine", json={"max_iterations": 3})

    body = res.json()
    assert body["committed"] is False and body["version_id"] == v1 and _head(client, wid) == v1
    assert body["report"]["tasks_unavailable"] == 1 and body["report"]["stop_reason"] == "no_executor_available"
    assert body["report"]["engines_registered"] == []


@pytest.mark.asyncio
async def test_a_registered_engine_is_used_and_its_result_is_committed():
    from apps.api.main import app

    def detector(task, world):
        ent = world.entities[task.metadata["entity_id"]]
        ent.extra_fields["attributes"][task.metadata["attribute"]] = {"value": "numpad", "basis": "visual", "p": 0.8}
        return True

    register_engine(RefinementKind.REDETECT_CROP, detector)
    try:
        client = TestClient(app)
        wid = await _make_world({"almirah": {"attributes": {"lock_type": {"value": None}}, "candidate_crops": {"lock_type": 128}}})
        body = client.post(f"/api/worlds/{wid}/refine", json={}).json()
        assert body["committed"] is True and body["report"]["engines_registered"] == ["redetect_crop"]
        stored = client.get(f"/api/worlds/{wid}/worldir").json()
        assert stored["entities"]["almirah"]["custom_properties"]["attributes"]["lock_type"]["value"] == "numpad"
    finally:
        unregister_engine(RefinementKind.REDETECT_CROP)


@pytest.mark.asyncio
async def test_budget_is_bounded_unknown_and_foreign_worlds_are_404():
    from apps.api.main import app

    client = TestClient(app)
    wid = await _make_world({"x": {}})
    assert client.post(f"/api/worlds/{wid}/refine", json={"max_iterations": 999}).status_code == 422
    assert client.post(f"/api/worlds/{wid}/refine", json={"time_budget_s": 9999}).status_code == 422
    assert client.post(f"/api/worlds/{wid}/refine", json={"vram_budget_mb": 0}).status_code == 422
    assert client.post(f"/api/worlds/{wid}/refine", json={"vram_budget_mb": 99999}).status_code == 422
    assert client.post("/api/worlds/wld_does_not_exist/refine", json={}).status_code == 404
    foreign = await _make_world({"x": {"needs_more_views": True}}, team_id="another-tenant")
    assert client.post(f"/api/worlds/{foreign}/refine", json={}).status_code == 404    # tenant isolation: not even confirmed to exist


@pytest.mark.asyncio
async def test_vram_budget_refuses_oversized_engine_and_evicts_lru_on_6gb_budget():
    from apps.api.main import app

    called: list[str] = []
    unloaded: list[str] = []

    def detector(task, world):
        called.append("detector")
        ent = world.entities[task.metadata["entity_id"]]
        ent.extra_fields["attributes"][task.metadata["attribute"]] = {"value": "numpad", "basis": "visual", "p": 0.85}
        return True

    def segmenter(task, world):
        called.append("segmenter")
        ent = world.entities[task.metadata["entity_id"]]
        ent.extra_fields["has_mask"] = True
        return True

    client = TestClient(app)

    # 1. Refusal when engine VRAM exceeds vram_budget_mb
    register_engine(RefinementKind.REDETECT_CROP, detector, model_name="dino_xl", vram_mb=4000.0)
    try:
        wid = await _make_world({"almirah": {"attributes": {"lock_type": {"value": None}}, "candidate_crops": {"lock_type": 128}}})
        v1 = _head(client, wid)
        refused = client.post(f"/api/worlds/{wid}/refine", json={"vram_budget_mb": 1000.0})
        assert refused.status_code == 200
        body = refused.json()
        assert body["committed"] is False and body["version_id"] == v1
        assert body["report"]["tasks_unavailable"] == 1
        assert body["report"]["stop_reason"] == "no_executor_available"
        assert body["report"]["vram_budget_mb"] == 1000.0
        assert body["report"]["vram_used_mb"] == 0.0
        assert called == []
    finally:
        unregister_engine(RefinementKind.REDETECT_CROP)

    # 2. Success + LRU eviction when two 3000 MB engines run sequentially under 5000 MB budget
    register_engine(
        RefinementKind.REDETECT_CROP,
        detector,
        model_name="detector_3g",
        vram_mb=3000.0,
        unload=lambda: unloaded.append("detector_3g"),
    )
    register_engine(
        RefinementKind.SEGMENT,
        segmenter,
        model_name="sam2_3g",
        vram_mb=3000.0,
        unload=lambda: unloaded.append("sam2_3g"),
    )
    try:
        wid2 = await _make_world({
            "almirah": {
                "attributes": {"lock_type": {"value": None}},
                "candidate_crops": {"lock_type": 128},
                "eligible_for_mask": True,
            }
        })
        res = client.post(f"/api/worlds/{wid2}/refine", json={"vram_budget_mb": 5000.0, "max_iterations": 4})
        assert res.status_code == 200
        body = res.json()
        assert body["committed"] is True
        assert set(called) == {"detector", "segmenter"}
        assert unloaded == ["sam2_3g", "detector_3g"]
        assert body["report"]["vram_used_mb"] == 3000.0
        assert len(body["report"]["loaded_models"]) == 1
    finally:
        unregister_engine(RefinementKind.REDETECT_CROP)
        unregister_engine(RefinementKind.SEGMENT)


@pytest.mark.asyncio
async def test_registered_engine_returning_false_commits_nothing():
    from apps.api.main import app

    def noop_detector(task, world):
        return False

    register_engine(RefinementKind.REDETECT_CROP, noop_detector, model_name="grounding_dino_tiny_fp16")
    try:
        client = TestClient(app)
        wid = await _make_world({"almirah": {"attributes": {"lock_type": {"value": None}}, "candidate_crops": {"lock_type": 128}}})
        v1 = _head(client, wid)
        res = client.post(f"/api/worlds/{wid}/refine", json={"vram_budget_mb": 2000.0, "max_iterations": 2})
        assert res.status_code == 200
        body = res.json()
        assert body["committed"] is False and body["version_id"] == v1
        assert body["reason"] == "refinement changed nothing"
        assert body["report"]["tasks_succeeded"] == 0
        assert body["report"]["vram_used_mb"] == 1700.0
        assert body["report"]["loaded_models"] == ["grounding_dino_tiny_fp16"]
    finally:
        unregister_engine(RefinementKind.REDETECT_CROP)


@pytest.mark.asyncio
async def test_startup_registers_redetect_crop_and_refuses_without_real_image(tmp_path):
    from PIL import Image

    from apps.api.main import app
    from perception.detection.redetect_crop_engine import grounded_redetect_crop_engine

    # 1. Startup wires redetect_crop when Grounding DINO is available, and still refuses
    #    synthetic entities that lack real image/bbox evidence.
    try:
        with TestClient(app) as client:
            wid = await _make_world({"almirah": {"attributes": {"lock_type": {"value": None}}, "candidate_crops": {"lock_type": 128}}})
            v1 = _head(client, wid)
            res = client.post(f"/api/worlds/{wid}/refine", json={"max_iterations": 2})
            assert res.status_code == 200
            body = res.json()
            assert body["committed"] is False and body["version_id"] == v1
            assert body["report"]["tasks_unavailable"] == 1
            assert body["report"]["stop_reason"] == "no_executor_available"
    finally:
        unregister_engine(RefinementKind.REDETECT_CROP)

    # 2. With a real crop image + bbox + ontology_path + scorer_factory, grounded_redetect_crop_engine resolves & commits.
    img_path = tmp_path / "crop.png"
    Image.new("RGB", (160, 160), (120, 120, 120)).save(img_path)

    def _fake_scorer():
        def score(_crop, phrase: str) -> float:
            return 0.9 if "keypad" in phrase else 0.1
        return score

    register_engine(
        RefinementKind.REDETECT_CROP,
        lambda t, w: grounded_redetect_crop_engine(t, w, scorer_factory=_fake_scorer),
        model_name="grounding_dino_tiny_fp16",
    )
    try:
        client = TestClient(app)
        wid2 = await _make_world({
            "almirah": {
                "ontology_path": "storage.almirah",
                "crop_image_path": str(img_path),
                "crop_bbox_px": [10, 10, 140, 140],
                "attributes": {"lock_type": {"value": None}},
                "candidate_crops": {"lock_type": 128},
            }
        })
        res = client.post(f"/api/worlds/{wid2}/refine", json={"vram_budget_mb": 2000.0})
        assert res.status_code == 200
        body = res.json()
        assert body["committed"] is True
        assert body["report"]["tasks_succeeded"] == 1
        assert body["report"]["vram_used_mb"] == 1700.0
        stored = client.get(f"/api/worlds/{wid2}/worldir").json()
        assert stored["entities"]["almirah"]["custom_properties"]["attributes"]["lock_type"]["value"] == "numpad"
    finally:
        unregister_engine(RefinementKind.REDETECT_CROP)
        unregister_engine(RefinementKind.SEGMENT)


@pytest.mark.asyncio
async def test_refine_releases_model_pool_on_engine_error():
    from apps.api.main import app

    unloaded: list[str] = []

    def crashing_engine(task, world):
        raise RuntimeError("cuda oom")

    register_engine(
        RefinementKind.REDETECT_CROP,
        crashing_engine,
        model_name="crash_model",
        vram_mb=1500.0,
        unload=lambda: unloaded.append("crash_model"),
    )
    try:
        client = TestClient(app, raise_server_exceptions=False)
        wid = await _make_world({"almirah": {"attributes": {"lock_type": {"value": None}}, "candidate_crops": {"lock_type": 128}}})
        res = client.post(f"/api/worlds/{wid}/refine", json={"vram_budget_mb": 2000.0})
        assert res.status_code == 500
        assert unloaded == ["crash_model"]
    finally:
        unregister_engine(RefinementKind.REDETECT_CROP)


def test_redetect_unload_hook_really_releases_the_grounding_dino_model(monkeypatch):
    """The unload hook imported a function that does not exist and swallowed the ImportError, so the model (and its VRAM)
    was never released after a redetect. It must call the real unloader."""
    from engine.pipeline import open_vocab_furniture
    from perception.detection import redetect_crop_engine

    calls: list[int] = []
    monkeypatch.setattr(open_vocab_furniture, "unload_open_vocab_furniture", lambda: calls.append(1))
    redetect_crop_engine._unload_grounding_dino()
    assert calls == [1]


@pytest.mark.asyncio
async def test_refine_releases_model_pool_on_asyncio_cancellation():
    import asyncio
    import threading

    from apps.api.auth import AuthContext, Role
    from apps.api.db import get_sessionmaker
    from apps.api.routes_worlds_refine import RefineIn, refine_world

    started = threading.Event()
    allow_finish = threading.Event()
    finished = threading.Event()
    unloaded: list[str] = []

    def slow_engine(task, world):
        started.set()
        allow_finish.wait(timeout=5.0)
        finished.set()
        return False

    register_engine(
        RefinementKind.REDETECT_CROP,
        slow_engine,
        model_name="slow_model",
        vram_mb=1500.0,
        unload=lambda: unloaded.append("slow_model"),
    )
    try:
        wid = await _make_world({"almirah": {"attributes": {"lock_type": {"value": None}}, "candidate_crops": {"lock_type": 128}}})
        auth = AuthContext(user_id="u1", tenant_id="default", role=Role.EDITOR, project_id=None)
        async with get_sessionmaker()() as db:
            coro = refine_world(wid, RefineIn(vram_budget_mb=2000.0), db=db, auth=auth)
            task = asyncio.create_task(coro)

            async def _wait_started() -> None:
                while not started.is_set():
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(_wait_started(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5.0)
            # Active call still holds the device: must NOT unload mid-inference.
            assert unloaded == []
            allow_finish.set()
            assert finished.wait(timeout=5.0)
        for _ in range(50):
            if unloaded:
                break
            await asyncio.sleep(0.02)
        assert unloaded == ["slow_model"]
    finally:
        allow_finish.set()
        unregister_engine(RefinementKind.REDETECT_CROP)


@pytest.mark.asyncio
async def test_sam2_segment_engine_execution_refusal_and_no_change(tmp_path):
    import numpy as np
    from PIL import Image

    from apps.api.main import app
    from perception.segmentation.sam2_box_prompter import Sam2Unavailable
    from perception.segmentation.sam2_segment_engine import sam2_segment_engine

    img_path = tmp_path / "room.png"
    Image.new("RGB", (120, 120), (80, 90, 100)).save(img_path)

    # 1. Unavailable when Sam2Unavailable is raised or no image/bbox exists -> tasks_unavailable == 1, committed == False
    def _unavail_prompter():
        class _P:
            def masks_for_boxes(self, _im, _boxes):
                raise Sam2Unavailable("missing sam2")
        return _P()

    register_engine(
        RefinementKind.SEGMENT,
        lambda t, w: sam2_segment_engine(t, w, prompter_factory=_unavail_prompter),
        model_name="sam2_1_hiera_small_fp32",
    )
    try:
        client = TestClient(app)
        wid_missing = await _make_world({"sofa": {"eligible_for_mask": True}})
        r_missing = client.post(f"/api/worlds/{wid_missing}/refine", json={"vram_budget_mb": 1000.0})
        assert r_missing.status_code == 200
        b_missing = r_missing.json()
        assert b_missing["committed"] is False
        assert b_missing["report"]["tasks_unavailable"] == 1
        assert b_missing["report"]["stop_reason"] == "no_executor_available"
    finally:
        unregister_engine(RefinementKind.SEGMENT)

    # 2. Empty mask from prompter -> no-change (committed == False, tasks_succeeded == 0)
    def _empty_prompter():
        class _P:
            def masks_for_boxes(self, _im, _boxes):
                return [np.zeros((120, 120), dtype=bool)]
        return _P()

    register_engine(
        RefinementKind.SEGMENT,
        lambda t, w: sam2_segment_engine(t, w, prompter_factory=_empty_prompter),
        model_name="sam2_1_hiera_small_fp32",
    )
    try:
        client = TestClient(app)
        wid_empty = await _make_world({
            "sofa": {
                "eligible_for_mask": True,
                "crop_image_path": str(img_path),
                "crop_bbox_px": [10, 10, 90, 90],
            }
        })
        r_empty = client.post(f"/api/worlds/{wid_empty}/refine", json={"vram_budget_mb": 2000.0, "max_iterations": 2})
        assert r_empty.status_code == 200
        b_empty = r_empty.json()
        assert b_empty["committed"] is False
        assert b_empty["report"]["tasks_succeeded"] == 0
        assert b_empty["report"]["vram_used_mb"] == 1670.0
    finally:
        unregister_engine(RefinementKind.SEGMENT)

    # 3. Valid mask -> commits VISUAL_MASK + topology + 1670 MB ModelPool tracking + license/weight diagnostics
    def _valid_prompter():
        class _P:
            def masks_for_boxes(self, _im, _boxes):
                m = np.zeros((120, 120), dtype=bool)
                m[20:80, 20:80] = True
                return [m]
        return _P()

    register_engine(
        RefinementKind.SEGMENT,
        lambda t, w: sam2_segment_engine(t, w, prompter_factory=_valid_prompter),
        model_name="sam2_1_hiera_small_fp32",
        license="Apache-2.0",
        code_license="Apache-2.0",
        checkpoint_license="Apache-2.0",
        weight_available=True,
        hardware_supported=True,
    )
    try:
        client = TestClient(app)
        wid_ok = await _make_world({
            "sofa": {
                "eligible_for_mask": True,
                "crop_image_path": str(img_path),
                "crop_bbox_px": [10, 10, 90, 90],
            }
        })
        # 3a. VRAM budget refusal (< 1670 MB)
        r_refused = client.post(f"/api/worlds/{wid_ok}/refine", json={"vram_budget_mb": 1000.0})
        assert r_refused.status_code == 200
        b_refused = r_refused.json()
        assert b_refused["committed"] is False
        assert b_refused["report"]["tasks_unavailable"] == 1
        assert b_refused["report"]["stop_reason"] == "no_executor_available"

        # 3b. Success within budget
        r_ok = client.post(f"/api/worlds/{wid_ok}/refine", json={"vram_budget_mb": 2000.0})
        assert r_ok.status_code == 200
        b_ok = r_ok.json()
        assert b_ok["committed"] is True
        assert b_ok["report"]["tasks_succeeded"] == 1
        assert b_ok["report"]["vram_used_mb"] == 1670.0
        assert b_ok["report"]["loaded_models"] == ["sam2_1_hiera_small_fp32"]
        diag = b_ok["report"]["engine_diagnostics"]["segment"]
        assert diag["license"] == "Apache-2.0"
        assert diag["weight_available"] is True
        assert diag["vram_mb"] == 1670.0
        stored = client.get(f"/api/worlds/{wid_ok}/worldir").json()
        seg = stored["entities"]["sofa"]["custom_properties"]["segmentation"]
        assert seg["mask_state"] == "visual_mask"
        assert seg["backend"] == "sam2.1-hiera-small"
        assert seg["is_visual_mask"] is True
        # Persistence & reload check via /versions and /worlds/{id}
        assert _head(client, wid_ok) == b_ok["version_id"]
        versions = client.get(f"/api/worlds/{wid_ok}/versions").json()
        assert any(v["id"] == b_ok["version_id"] and v.get("label") == "refinement" for v in versions)
    finally:
        unregister_engine(RefinementKind.SEGMENT)

    # 4. Missing weights vs unsupported hardware reported distinctly
    register_engine(
        RefinementKind.SEGMENT,
        lambda t, w: sam2_segment_engine(t, w, availability_probe=lambda: False),
        model_name="sam2_1_hiera_small_fp32",
        license="Apache-2.0",
        code_license="Apache-2.0",
        checkpoint_license="Apache-2.0",
        weight_available=False,
        hardware_supported=True,
        unavailable_reason="missing_weights: sam2.1-hiera-small weights not cached",
    )
    try:
        client = TestClient(app)
        wid_nowt = await _make_world({
            "sofa": {
                "eligible_for_mask": True,
                "crop_image_path": str(img_path),
                "crop_bbox_px": [10, 10, 90, 90],
            }
        })
        r_nowt = client.post(f"/api/worlds/{wid_nowt}/refine", json={"vram_budget_mb": 1000.0})
        assert r_nowt.status_code == 200
        b_nowt = r_nowt.json()
        assert b_nowt["committed"] is False
        assert b_nowt["report"]["tasks_unavailable"] == 1
        seg_diag = b_nowt["report"]["engine_diagnostics"]["segment"]
        assert seg_diag["weight_available"] is False
        assert seg_diag["hardware_supported"] is True
        assert seg_diag["code_license"] == "Apache-2.0"
        assert seg_diag["checkpoint_license"] == "Apache-2.0"
        assert seg_diag["unavailable_reason"].startswith("missing_weights:")
    finally:
        unregister_engine(RefinementKind.SEGMENT)

    register_engine(
        RefinementKind.SEGMENT,
        lambda t, w: None,
        model_name="sam2_1_hiera_small_fp32",
        license="Apache-2.0",
        weight_available=True,
        hardware_supported=False,
        unavailable_reason="unsupported_hardware: CUDA or torch unavailable",
    )
    try:
        client = TestClient(app)
        r_nohw = client.post(f"/api/worlds/{wid_nowt}/refine", json={"vram_budget_mb": 1000.0})
        assert r_nohw.status_code == 200
        b_nohw = r_nohw.json()
        assert b_nohw["committed"] is False
        assert b_nohw["report"]["tasks_unavailable"] == 1
        hw_diag = b_nohw["report"]["engine_diagnostics"]["segment"]
        assert hw_diag["weight_available"] is True
        assert hw_diag["hardware_supported"] is False
        assert hw_diag["unavailable_reason"].startswith("unsupported_hardware:")
    finally:
        unregister_engine(RefinementKind.SEGMENT)


def test_redetect_unload_hook_really_releases_the_grounding_dino_model(monkeypatch):
    """The unload hook must call the real unloader (unload_open_vocab_furniture)."""
    from engine.pipeline import open_vocab_furniture
    from perception.detection import redetect_crop_engine

    calls: list[int] = []
    monkeypatch.setattr(open_vocab_furniture, "unload_open_vocab_furniture", lambda: calls.append(1))
    redetect_crop_engine._unload_grounding_dino()
    assert calls == [1]
