"""The engine_groups model adapters, and their use through the one engine/multiengine registry."""

import sys
from pathlib import Path

import numpy as np
import pytest

from engine.multiengine import adapters
from engine.multiengine.contract import Device, EngineRequest, EngineRunStatus, Task
from engine.multiengine.registry import maximum_fidelity_registry
from engine_contracts.model_io import ModelInput
from engine_groups.calibration.models.opencv_calibration.adapter import OpenCvCalibrationAdapter
from engine_groups.depth_intelligence.models.depth_anything_v2.adapter import (
    DepthAnythingV2ModelAdapter,
)
from engine_groups.depth_intelligence.models.midas_dpt.adapter import MidasDPTModelAdapter
from engine_groups.feature_matching.models.lightglue_disk.adapter import LightGlueDiskModelAdapter
from reconstruction.matching.interface import MatchResult

ROOT = Path(__file__).resolve().parents[1]
FX, CX, CY = 800.0, 320.0, 240.0


def _views():
    """Exact pinhole projections of a flat 7x6 board from four poses."""
    import cv2

    board = np.zeros((42, 3))
    board[:, :2] = np.mgrid[0:7, 0:6].T.reshape(-1, 2) * 0.05
    k = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])
    obj, img = [], []
    for rvec in ([0.3, 0.1, 0.0], [-0.2, 0.35, 0.1], [0.15, -0.3, -0.1], [-0.3, -0.15, 0.05]):
        pts, _ = cv2.projectPoints(board, np.array(rvec), np.array([-0.15, -0.12, 0.6]), k, None)
        obj.append(board.tolist())
        img.append(pts.reshape(-1, 2).tolist())
    return {"object_points": obj, "image_points": img, "image_size": [640, 480]}


@pytest.mark.parametrize("cls", [OpenCvCalibrationAdapter, DepthAnythingV2ModelAdapter,
                                 MidasDPTModelAdapter, LightGlueDiskModelAdapter])
def test_ids_are_strings_everywhere(cls):
    a = cls()
    assert isinstance(a.model_id(), str) and isinstance(a.port_id(), str)
    assert a.health()["model_id"] == a.model_id()


def test_calibration_recovers_the_intrinsics():
    a = OpenCvCalibrationAdapter()
    out = a.run(ModelInput(model_id=a.model_id(), payload=_views(), format="point_correspondence"))
    assert out.ok() and out.model_id == "opencv_calibration"
    got = out.results.items[0].payload
    assert got["reprojection_error_rms"] < 0.01
    assert got["camera_matrix"][0][0] == pytest.approx(FX, rel=0.01)


class _FakeMatcher:
    name = "lightglue@disk"

    def __init__(self, paths, **_):
        self.paths, self._feat, self.unloaded = dict(paths), {}, False

    def match(self, a, b):
        pts = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        return MatchResult(a=a, b=b, points_a=pts, points_b=pts + 1, matches=3, inliers=2,
                           inlier_ratio=2 / 3, runtime_s=0.0, matcher=self.name)

    def unload(self):
        self.unloaded = True


@pytest.fixture
def fake_matcher(monkeypatch):
    import engine_groups.feature_matching.models.lightglue_disk.adapter as mod

    monkeypatch.setattr(mod, "LightGlueMatcher", _FakeMatcher)


def test_lightglue_reports_the_matcher_result(fake_matcher):
    a = LightGlueDiskModelAdapter()
    out = a.run(ModelInput(model_id=a.model_id(), format="image_pair",
                           payload={"image_a": "x.jpg", "image_b": "y.jpg"}))
    got = out.results.items[0].payload
    assert (got["num_matches"], got["num_inliers"]) == (3, 2)
    assert got["keypoints_b"] == [[2.0, 3.0], [4.0, 5.0]]
    assert (got["image_a"], got["image_b"]) == ("x.jpg", "y.jpg")


def test_all_four_models_are_in_the_one_registry():
    reg = maximum_fidelity_registry()
    built = adapters.create_adapters_for_registry(reg)
    for engine_id in ("opencv_calibration", "lightglue_disk", "midas", "depth_anything"):
        assert reg.get(engine_id).engine_id == engine_id
        assert engine_id in built


def test_calibration_runs_as_an_engine():
    built = adapters.create_adapters_for_registry(maximum_fidelity_registry())
    run = built["opencv_calibration"].run(EngineRequest(sources=("board",), payload=_views()), Device("cpu"))
    assert run.status is EngineRunStatus.SUCCEEDED, run.error
    assert run.observations[0].task == Task.CALIBRATION.value
    assert run.observations[0].predicted["camera_matrix"][0][0] == pytest.approx(FX, rel=0.01)


def test_calibration_engine_refuses_a_request_without_correspondences():
    built = adapters.create_adapters_for_registry(maximum_fidelity_registry())
    run = built["opencv_calibration"].run(EngineRequest(sources=("board",)), Device("cpu"))
    assert run.status is EngineRunStatus.FAILED and run.error_kind == "invalid_input"


def test_lightglue_runs_as_an_engine(fake_matcher, tmp_path, monkeypatch):
    import engine.multiengine.adapters.matcher_lightglue_disk as mod
    from engine.multiengine.contract import Availability, AvailabilityStatus

    ok = Availability(AvailabilityStatus.AVAILABLE, "ok", evidence=("test",))
    adapter = mod.LightGlueDiskEngineAdapter(mod.SPEC)
    monkeypatch.setattr(adapter, "check_available", lambda: ok)
    paths = {}
    for name in ("v1", "v2", "v3"):
        (tmp_path / name).write_bytes(b"x")
        paths[name] = str(tmp_path / name)
    run = adapter.run(EngineRequest(sources=("v1", "v2", "v3"), payload={"image_paths": paths}), Device("cpu"))
    assert run.status is EngineRunStatus.SUCCEEDED, run.error
    assert [(o.source_id, o.predicted["image_b"]) for o in run.observations] == [("v1", "v2"), ("v2", "v3")]
    refused = adapter.run(EngineRequest(sources=("v1", "nope"), payload={"image_paths": paths}), Device("cpu"))
    assert refused.error_kind == "invalid_input"


def test_engine_group_tests_are_in_a_ci_shard(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import ci_shard_tests

    monkeypatch.chdir(ROOT)
    on_disk = [p.relative_to(ROOT).as_posix() for p in (ROOT / "engine_groups").rglob("test_*.py")]
    assert on_disk and set(on_disk) <= set(ci_shard_tests.all_test_files())
