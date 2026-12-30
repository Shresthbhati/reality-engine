"""Ensemble depth (option ``ensemble_depth``, off by default) on synthetic scenes with known truth; models are faked.

``pytest tests/test_depth_ensemble.py -s`` prints the single-vs-ensemble table.
"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.multiengine import hub_models as hub
from engine.multiengine.depth_ensemble import fuse_metric
from engine.pipeline.vertical_slice import VerticalSliceOptions, ensemble_depth_stage
from evidence.session import EvidenceItem, EvidenceKind
from reconstruction.backend.interface import ReconstructedCameraPose, ReconstructedPoint, ReconstructionResult

W, H, F = 160, 120, 120.0
DA, DPT = "depth_anything_v2_small", "dpt_hybrid"


def truth() -> np.ndarray:
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = 4.0 + 1.5 * u / W + 0.5 * v / H
    z[40:90, 50:100] = 3.0  # a box in front of the wall: a depth step
    return z


def model(z, rng, *, scale=1.0, shift=0.0, noise=0.0, holes=0.0, outliers=0.0, warp=0.0) -> np.ndarray:
    """A relative INVERSE depth output: unknown scale/shift, multiplicative noise, zero holes, gross outliers."""
    u = np.linspace(0, 1, z.shape[1])
    inv = 1.0 / (z * (1.0 + warp * np.sin(2 * np.pi * u)))
    inv = inv * (1.0 + noise * rng.standard_normal(z.shape))
    bad = rng.random(z.shape) < outliers
    inv[bad] *= rng.uniform(0.3, 3.0, bad.sum())
    out = (inv + shift) * scale
    out[rng.random(z.shape) < holes] = 0.0
    return out.astype(np.float32)


def run(tmp_path, monkeypatch, outputs: dict, z=None, intrinsics_size=(W, H), seed=0, scale_state="metric"):
    z = truth() if z is None else z
    rng = np.random.default_rng(100 + seed)
    rows, cols = rng.integers(0, H - 1, 400), rng.integers(0, W - 1, 400)
    points = [ReconstructedPoint(position=((c + 0.5 - W / 2) / F * z[r, c], (r + 0.5 - H / 2) / F * z[r, c], float(z[r, c])),
                                 track_id=f"s{i}", source_evidence_ids=["e1"]) for i, (r, c) in enumerate(zip(rows, cols))]
    result = ReconstructionResult(points=points, registration_status="success",
                                  camera_poses=[ReconstructedCameraPose("e1", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))])
    photo = tmp_path / "p.png"
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (H, W, 3), np.uint8)).save(photo)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "home"))
    monkeypatch.setattr(hub, "downloaded", lambda key: key in outputs)
    monkeypatch.setattr(hub, "dev_mode", lambda: True)
    monkeypatch.setattr(hub, "load", lambda key, device=None: key)

    def infer(key, loaded, images, labels=None):
        if isinstance(outputs[key], Exception):
            raise outputs[key]
        return {"depth": outputs[key]}

    monkeypatch.setattr(hub, "infer", infer)
    options = VerticalSliceOptions(ensemble_depth=True, image_size=intrinsics_size, depth_stride=4,
                                   intrinsics=(F, F, intrinsics_size[0] / 2, intrinsics_size[1] / 2))
    items = [EvidenceItem(id="e1", kind=EvidenceKind.PHOTO, source_uri=photo.as_uri())]
    facts, maps = ensemble_depth_stage(result, items, options, scale_state)
    return facts, maps, result


def score(depth, z) -> tuple[float, float, float]:
    """(median abs rel, share of pixels off by > 10%, coverage)."""
    ok = np.isfinite(depth)
    err = np.abs(depth[ok] - z[ok]) / z[ok]
    return float(np.median(err)), float((err > 0.1).mean()), float(ok.mean())


SCENARIOS = {
    "independent noise": ({"noise": .06, "holes": .05}, {"noise": .06, "holes": .05}),
    "independent outliers": ({"noise": .02, "outliers": .15}, {"noise": .02, "outliers": .15}),
    "correlated warp": ({"noise": .01, "warp": .08}, {"noise": .01, "warp": .08}),
    "one model bad": ({"noise": .01}, {"noise": .2, "warp": .12}),
    "unknown shift (one)": ({"noise": .01}, {"noise": .01, "shift": .04}),
}


def _outputs(a, b, seed):
    rng = np.random.default_rng(seed)
    return {DA: model(truth(), rng, scale=7.0, **a), DPT: model(truth(), rng, scale=900.0, **b)}


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    rows = {}
    for name, (a, b) in SCENARIOS.items():
        outputs = _outputs(a, b, seed=1)
        with pytest.MonkeyPatch.context() as mp:
            row = {}
            for label, members in (("depth_anything", [DA]), ("dpt", [DPT]), ("ensemble", [DA, DPT]), ("ensemble, no rejection", [DA, DPT])):
                if label.endswith("rejection"):
                    mp.setattr(fuse_metric, "__defaults__", (np.inf,))
                _, maps, _ = run(tmp_path_factory.mktemp("s"), mp, {k: outputs[k] for k in members})
                row[label] = score(maps[0].values, truth())
        rows[name] = row
    print("\nscenario | model | median abs_rel | >10% off | coverage")
    for name, row in rows.items():
        for label, (med, bad, cov) in row.items():
            print(f"{name} | {label} | {med:.4f} | {bad:.3f} | {cov:.3f}")
    return rows


def test_fusion_reduces_independent_error(table):
    for name in ("independent noise", "independent outliers"):
        row = table[name]
        assert row["ensemble"][0] < min(row["depth_anything"][0], row["dpt"][0])
        assert row["ensemble"][1] <= min(row["depth_anything"][1], row["dpt"][1])


def test_fusion_does_not_fix_shared_error_and_can_lose_to_best_single(table):
    row = table["correlated warp"]
    assert row["ensemble"][0] > 0.8 * row["depth_anything"][0]
    row = table["one model bad"]
    assert row["ensemble"][0] > row["depth_anything"][0]


def test_exact_models_recover_truth_across_unrelated_scales(tmp_path, monkeypatch):
    facts, maps, result = run(tmp_path, monkeypatch, _outputs({}, {}, 0))
    assert facts["status"] == "ran" and facts["families"] == ["depth_anything", "midas_dpt"]
    med, bad, cov = score(maps[0].values, truth())
    assert med < 0.005 and cov == 1.0
    assert maps[0].unit == "meters" and facts["dense_points"] > 500
    assert facts["dense_points_with_colour"] == facts["dense_points"]


@pytest.mark.parametrize("state, units", [("metric", "meters"), ("relative", "sfm_gauge"), ("unknown", "sfm_gauge")])
def test_units_follow_scale_state(tmp_path, monkeypatch, state, units):
    facts, maps, _ = run(tmp_path, monkeypatch, _outputs({}, {}, 0), scale_state=state)
    assert facts["scale_state"] == state and facts["units"] == units and maps[0].unit == units
    assert facts["dense_points"] > 500 and "residual_median_m" not in facts


def test_unprojection_uses_z_depth_not_ray_length(tmp_path, monkeypatch):
    z = np.full((H, W), 5.0)
    out = (1.0 / z).astype(np.float32)
    _, _, result = run(tmp_path, monkeypatch, {DA: out}, z=z)
    dense = np.array([p.position for p in result.points[400:]])
    assert np.allclose(dense[:, 2], 5.0, atol=1e-3)


def test_holes_in_every_model_stay_holes(tmp_path, monkeypatch):
    outputs = _outputs({}, {}, 0)
    for d in outputs.values():
        d[10:20, 10:20] = 0.0
        d[30:35, 30:35] = np.nan
    _, maps, _ = run(tmp_path, monkeypatch, outputs)
    assert np.isnan(maps[0].values[10:20, 10:20]).all() and np.isnan(maps[0].values[30:35, 30:35]).all()
    assert not maps[0].valid_mask[15, 15]


def test_failed_member_is_recorded_and_one_family_is_not_called_an_ensemble(tmp_path, monkeypatch):
    outputs = {DA: _outputs({}, {}, 0)[DA], DPT: RuntimeError("out of memory")}
    facts, _, _ = run(tmp_path, monkeypatch, outputs)
    assert facts["model"] == "single_family" and facts["members"] == [DA]
    assert "out of memory" in facts["members_failed"][DPT]


def test_resolution_mismatch_is_refused_not_misaligned(tmp_path, monkeypatch):
    facts, maps, result = run(tmp_path, monkeypatch, _outputs({}, {}, 0), intrinsics_size=(W * 2, H * 2))
    assert facts["status"] == "skipped" and not maps and len(result.points) == 400
    assert any("does not match" in v for v in facts["members_failed"].values())


@pytest.mark.parametrize("bad", [np.zeros((H, W), np.float32), np.full((H, W), np.nan, np.float32)])
def test_metricization_failure_adds_no_points(tmp_path, monkeypatch, bad):
    facts, maps, result = run(tmp_path, monkeypatch, {DA: bad})
    assert facts["status"] == "skipped" and facts["metricize_failed"] == 1 and not maps and len(result.points) == 400


def test_deterministic(tmp_path, monkeypatch):
    outputs = _outputs({"noise": .05}, {"noise": .05}, 3)
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a = run(tmp_path / "a", monkeypatch, outputs)[1][0].values
    b = run(tmp_path / "b", monkeypatch, outputs)[1][0].values
    assert np.array_equal(a, b, equal_nan=True)


def test_fuse_metric_two_families_is_the_midpoint_not_the_minimum():
    fused, _ = fuse_metric({DA: np.full((2, 2), 2.0), DPT: np.full((2, 2), 2.2)})
    assert np.allclose(fused, 2.1)


def test_fuse_metric_rejects_disagreement_and_family_copies_are_one_vote():
    fused, stats = fuse_metric({DA: np.full((1, 1), 2.0), DPT: np.full((1, 1), 4.0)})
    assert np.isnan(fused).all() and stats["rejected_disagreement"] == 1
    fused, stats = fuse_metric({DA: np.full((1, 1), 2.0), "depth_anything_v2_base": np.full((1, 1), 2.0),
                                DPT: np.full((1, 1), 2.4)})
    assert np.allclose(fused, 2.2) and stats["families"] == ["depth_anything", "midas_dpt"]


def test_fuse_metric_rejects_bad_input():
    with pytest.raises(ValueError):
        fuse_metric({})
    with pytest.raises(ValueError):
        fuse_metric({DA: np.ones((2, 2)), DPT: np.ones((3, 3))})


def test_scale_alignment_never_fabricates_at_holes():
    from engine.math import Quat, Vec3
    from engine.multiengine.depth_scale_alignment import align_relative_depth_to_metric
    from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera

    camera = PinholeCamera(CameraIntrinsics(fx=F, fy=F, cx=W / 2, cy=H / 2, width=W, height=H),
                           CameraExtrinsics(position=Vec3(0, 0, 0), rotation=Quat(1, 0, 0, 0)))
    z = truth()
    depth = (1.0 / z).astype(np.float32)
    depth[0:5, 0:5], depth[5:10, 0:5] = 0.0, np.nan
    pts = [((c + 0.5 - W / 2) / F * z[r, c], (r + 0.5 - H / 2) / F * z[r, c], z[r, c])
           for r in range(12, H, 9) for c in range(7, W, 11)]
    res = align_relative_depth_to_metric(depth, camera, pts)
    assert res.is_aligned, res.rejection_reason
    assert np.isnan(res.aligned_depth_map[0:10, 0:5]).all()
    assert np.isfinite(res.aligned_depth_map[20:, 20:]).all()
