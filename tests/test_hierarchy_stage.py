"""B04 wiring: with ``perception_hierarchy`` on, s09 persists a whole -> part observations artifact."""
from types import SimpleNamespace as N

import pytest
from PIL import Image

from engine.pipeline import hierarchy_record
from engine.pipeline.stages import s09_perception
from engine.pipeline.stages.base import StageContext
from perception.detection.grounded_small import RawDetection
from world_ir.observation_table import ObservationTable


class _Det:
    def __init__(self, available=True):
        self._ok = available

    def available(self):
        return (True, "") if self._ok else (False, "weights not cached")

    def detect(self, img, queries):
        if "wardrobe" in queries:
            return [RawDetection("wardrobe", 0.9, (10, 10, 390, 390))]
        if "door" in queries:
            return [RawDetection("door", 0.8, (100, 100, 130, 140))]
        return []


@pytest.fixture()
def items(tmp_path):
    out = []
    for n in ("im1", "im2"):
        Image.new("RGB", (400, 400)).save(tmp_path / f"{n}.png")
        out.append(N(id=n, source_uri=str(tmp_path / f"{n}.png")))
    return out


def test_parts_point_at_their_whole_across_photos(items):
    table, fact = hierarchy_record.observe_hierarchy(items, detector=_Det())
    assert fact["status"] == "ran" and fact["images"] == 2 and fact["parts"] > 0
    for i, parent in enumerate(table.parent_obs):
        if parent >= 0:
            assert table.image_id[parent] == table.image_id[i]


def test_missing_weights_are_recorded_not_reported_as_nothing_found(items):
    table, fact = hierarchy_record.observe_hierarchy(items, detector=_Det(available=False))
    assert table is None and fact == {"status": "unavailable", "reason": "weights not cached"}


def test_stage_writes_the_observations_artifact(items, monkeypatch, tmp_path):
    from engine.pipeline import vertical_slice as vs

    monkeypatch.setattr(vs, "run_perception", lambda *a: vs.PerceptionOutcome(facts={"status": "ran"}))
    monkeypatch.setattr(hierarchy_record, "_default_detector", _Det)
    saved = {}
    monkeypatch.setattr(s09_perception, "persist_observation_table",
                        lambda t: saved.setdefault("t", t) and ("abc", "sha256://abc"))
    ctx = StageContext(job_id="", workdir=tmp_path, artifacts={}, params={}, state={
        "pose": N(result=None, evidence_items=items), "layout": N(world=N(entities={}, geometries={}, metadata={})),
        "depth": N(metric_maps=[]), "vertical_slice_options": vs.VerticalSliceOptions(perception_hierarchy=True)})
    result = s09_perception.Perception().run(ctx)
    assert result.outputs["observations"] == "abc" and isinstance(saved["t"], ObservationTable) and len(saved["t"])


@pytest.mark.parametrize("fails", [False, True])
def test_the_detector_model_is_dropped_before_the_gpu_lock_releases(items, monkeypatch, tmp_path, fails):
    from engine.core import gpu_lock
    from engine.pipeline import open_vocab_furniture

    monkeypatch.setattr(gpu_lock, "LOCK", tmp_path / "gpu.lock")
    monkeypatch.setattr(open_vocab_furniture, "_MODEL", None)
    held = []
    monkeypatch.setattr(gpu_lock, "release_vram", lambda: held.append(open_vocab_furniture._MODEL))

    class Loading(_Det):
        def detect(self, img, queries):
            open_vocab_furniture._MODEL = object()  # what GroundedSmallDetector's _load() leaves behind
            if fails:
                raise RuntimeError("out of memory")
            return super().detect(img, queries)

    hierarchy_record.observe_hierarchy(items, detector=Loading())
    assert held == [None]
