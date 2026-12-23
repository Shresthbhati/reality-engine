"""Leftover-registration pass + COLMAP GPU decision wiring.

The mapper can leave photographs unplaced even when they match the placed set; after a fresh mapper run the
backend now offers them to the finished model (image_registrator -> point_triangulator -> bundle_adjuster)
and keeps the candidate only when verify_leftover_candidate accepts it. These tests use the same scripted
COLMAP steps as tests/test_mapper_retry.py -- no COLMAP binary is needed.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from reconstruction.backend import colmap_backend as cb
from reconstruction.backend import colmap_config as cc
from reconstruction.backend.interface import (
    ReconstructedCameraPose,
    ReconstructedPoint,
    ReconstructionResult,
)
from reconstruction.colmap_session import ColmapSession

N_INPUT = 10


def _pose(eid: str, x: float = 0.0) -> ReconstructedCameraPose:
    return ReconstructedCameraPose(evidence_id=eid, position=(x, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0))


def _points_for(ids: list[str], *, start: int = 0, n: int = 40, pairs: bool = False) -> list[ReconstructedPoint]:
    """Points observing each id in ``ids`` (optionally the whole list together)."""
    out = []
    for i in range(n):
        src = list(ids) if pairs else [ids[i % len(ids)]]
        out.append(ReconstructedPoint(position=(float(i), float(len(src)), float(start + i)),
                                      track_id=f"p{start + i}", source_evidence_ids=src))
    return out


def _baseline_strict() -> ReconstructionResult:
    ids = [f"ev{i}" for i in range(8)]
    # one connected covisibility component (every camera shares all 40 baseline points)
    pts = [ReconstructedPoint(position=(float(i), 0.0, float(i % 3)), track_id=f"b{i}", source_evidence_ids=ids)
           for i in range(40)]
    return ReconstructionResult(points=pts, camera_poses=[_pose(e, float(i)) for i, e in enumerate(ids)],
                                registration_status="partial",
                                registration_stats={"mean_reprojection_error_px": 0.40})


def _accepted_candidate() -> ReconstructionResult:
    base_ids = [f"ev{i}" for i in range(8)]
    new_ids = ["ev8", "ev9"]
    pts = [ReconstructedPoint(position=(float(i), 0.0, float(i % 3)), track_id=f"b{i}",
                              source_evidence_ids=base_ids + new_ids) for i in range(40)]
    # new cameras have 40 triangulated points and share them with placed cameras (not a bridged group)
    pts += [ReconstructedPoint(position=(float(i), 1.0, 0.0), track_id=f"n{i}", source_evidence_ids=["ev0", "ev8"])
            for i in range(40)]
    pts += [ReconstructedPoint(position=(float(i), 1.0, 1.0), track_id=f"m{i}", source_evidence_ids=["ev1", "ev9"])
            for i in range(40)]
    ids = base_ids + new_ids
    return ReconstructionResult(points=pts, camera_poses=[_pose(e, float(i)) for i, e in enumerate(ids)],
                                registration_status="success",
                                registration_stats={"mean_reprojection_error_px": 0.45})


# --------------------------------------------------------------------------- verification gate
def test_candidate_with_more_well_supported_cameras_is_accepted():
    verdict = cb.verify_leftover_candidate(_baseline_strict(), _accepted_candidate())
    assert verdict["accepted"] is True, verdict["reasons"]
    assert verdict["newly_registered"] == 2 and verdict["lost_cameras"] == 0
    assert verdict["new_camera_min_observations"] == 80
    assert verdict["mean_reprojection_error_px"] == 0.45


def test_candidate_that_places_no_one_is_rejected():
    base = _baseline_strict()
    verdict = cb.verify_leftover_candidate(base, base)
    assert verdict["accepted"] is False
    assert any("no previously unregistered" in r for r in verdict["reasons"])


def test_candidate_that_drops_a_placed_camera_is_rejected():
    cand = _accepted_candidate()
    dropped = ReconstructionResult(points=cand.points, camera_poses=cand.camera_poses[1:],
                                   registration_status="partial", registration_stats=cand.registration_stats)
    verdict = cb.verify_leftover_candidate(_baseline_strict(), dropped)
    assert verdict["accepted"] is False
    assert verdict["lost_cameras"] == 1
    assert any("dropped" in r for r in verdict["reasons"])


def test_candidate_with_thin_evidence_for_a_new_camera_is_rejected():
    cand = _accepted_candidate()
    thin = [p for p in cand.points if not (p.source_evidence_ids == ["ev1", "ev9"])]
    # ev9 now observes only the 40 shared baseline points -> still 40; instead strip ev9 from all points but 5
    kept = []
    ev9_count = 0
    for p in thin:
        if "ev9" in p.source_evidence_ids:
            ev9_count += 1
            if ev9_count > 5:
                p = ReconstructedPoint(position=p.position, track_id=p.track_id,
                                       source_evidence_ids=[e for e in p.source_evidence_ids if e != "ev9"])
        kept.append(p)
    thin_cand = ReconstructionResult(points=kept, camera_poses=cand.camera_poses,
                                     registration_status="partial", registration_stats=cand.registration_stats)
    verdict = cb.verify_leftover_candidate(_baseline_strict(), thin_cand)
    assert verdict["accepted"] is False
    assert verdict["new_camera_min_observations"] == 5
    assert any("observe fewer" in r for r in verdict["reasons"])


def test_new_camera_in_a_weakly_bridged_group_is_rejected():
    base_ids = [f"ev{i}" for i in range(8)]
    cand = _accepted_candidate()
    # the placed eight stay one connected component; the two new cameras share points only with each other
    pts = [ReconstructedPoint(position=(float(i), 0.0, 0.0), track_id=f"b{i}", source_evidence_ids=base_ids)
           for i in range(40)]
    pts += [ReconstructedPoint(position=(float(i), 2.0, 0.0), track_id=f"w{i}",
                               source_evidence_ids=["ev8", "ev9"]) for i in range(40)]
    cand2 = ReconstructionResult(points=pts, camera_poses=cand.camera_poses,
                                 registration_status="partial", registration_stats=cand.registration_stats)
    verdict = cb.verify_leftover_candidate(_baseline_strict(), cand2)
    assert verdict["accepted"] is False
    assert verdict["new_cameras_in_bridged_group"] >= 1
    assert any("bridged" in r for r in verdict["reasons"])


def test_candidate_with_worse_reprojection_error_is_rejected():
    cand = _accepted_candidate()
    bad = ReconstructionResult(points=cand.points, camera_poses=cand.camera_poses,
                               registration_status="success",
                               registration_stats={"mean_reprojection_error_px": 3.0})
    verdict = cb.verify_leftover_candidate(_baseline_strict(), bad)
    assert verdict["accepted"] is False
    assert any("reprojection error" in r for r in verdict["reasons"])


def test_candidate_that_moves_established_cameras_is_rejected():
    cand = _accepted_candidate()
    moved_poses = []
    for p in cand.camera_poses:
        if p.evidence_id == "ev0":
            moved_poses.append(ReconstructedCameraPose(evidence_id="ev0", position=p.position,
                                                       rotation=(0.0, 1.0, 0.0, 0.0)))
        else:
            moved_poses.append(p)
    moved = ReconstructionResult(points=cand.points, camera_poses=moved_poses,
                                 registration_status="success", registration_stats=cand.registration_stats)
    verdict = cb.verify_leftover_candidate(_baseline_strict(), moved)
    assert verdict["accepted"] is False
    assert verdict["established_rotation_drift_deg_max"] > 90.0
    assert any("drift" in r for r in verdict["reasons"])


# --------------------------------------------------------------------------- session flow
def _backend_with_script(tmp_path, monkeypatch, *, candidate_builder):
    backend = cb.ColmapReconstructionBackend(session=ColmapSession(tmp_path / "session"),
                                             colmap_binary=str(tmp_path / "no-colmap"), use_gpu=False)
    steps: list[tuple[str, list[str]]] = []

    def fake_step(step, args, env):
        steps.append((step, list(args)))

    def fake_parse_sparse_dir(sparse_dir, evidence_id_by_name, n_input, env):
        (sparse_dir / "0").mkdir(parents=True, exist_ok=True)
        (sparse_dir / "0" / "images.txt").write_text("# fake model\n")
        return _baseline_strict(), [sparse_dir / "0"], "0"

    def fake_parse_model_dir(model_dir, evidence_id_by_name, n_input, env):
        return candidate_builder(model_dir)

    monkeypatch.setattr(backend, "_run_step", fake_step)
    monkeypatch.setattr(backend, "_parse_sparse_dir", fake_parse_sparse_dir)
    monkeypatch.setattr(backend, "_parse_model_dir", fake_parse_model_dir)
    items = []
    for i in range(N_INPUT):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (64, 48)).save(p)
        items.append(SimpleNamespace(id=f"ev{i}", source_evidence_ids=[], source_uri=p.as_uri(), metadata={}))
    return backend, steps, items


def test_fresh_run_with_leftovers_invokes_registrator_and_adopts_verified_candidate(tmp_path, monkeypatch):
    backend, steps, items = _backend_with_script(tmp_path, monkeypatch, candidate_builder=lambda _d: _accepted_candidate())
    result = backend._reconstruct_in_session(items, env={}, gpu_flag="0")
    names = [s for s, _ in steps]
    assert names.count("mapper") == 1
    assert "image_registrator" in names and "point_triangulator" in names and "bundle_adjuster" in names
    tri = next(args for step, args in steps if step == "point_triangulator")
    assert tri[tri.index("--clear_points") + 1] == "0"
    assert len(result.camera_poses) == N_INPUT
    info = backend.last_run_info["leftover_registration"]
    assert info["status"] == "accepted" and info["newly_registered"] == 2


def test_fresh_run_keeps_mapper_model_when_leftover_candidate_is_rejected(tmp_path, monkeypatch):
    def rejected(_dir):
        cand = _accepted_candidate()
        # only 3 observations support ev9 -> rejected
        pts = []
        seen = 0
        for p in cand.points:
            if "ev9" in p.source_evidence_ids:
                seen += 1
                if seen > 3:
                    p = ReconstructedPoint(position=p.position, track_id=p.track_id,
                                           source_evidence_ids=[e for e in p.source_evidence_ids if e != "ev9"])
            pts.append(p)
        return ReconstructionResult(points=pts, camera_poses=cand.camera_poses,
                                    registration_status="partial", registration_stats=cand.registration_stats)

    backend, steps, items = _backend_with_script(tmp_path, monkeypatch, candidate_builder=rejected)
    result = backend._reconstruct_in_session(items, env={}, gpu_flag="0")
    assert len(result.camera_poses) == 8            # the mapper's model is kept
    info = backend.last_run_info["leftover_registration"]
    assert info["status"] == "rejected" and info["accepted"] is False
    assert any("observe fewer" in r for r in info["reasons"])
    assert not (backend.session.staging / "leftover").exists()


def test_no_leftover_pass_when_mapper_places_every_photograph(tmp_path, monkeypatch):
    def all_ten(_dir):
        return _accepted_candidate()

    backend, steps, items = _backend_with_script(tmp_path, monkeypatch, candidate_builder=all_ten)
    # baseline that already registers everyone
    def full_parse(sparse_dir, evidence_id_by_name, n_input, env):
        (sparse_dir / "0").mkdir(parents=True, exist_ok=True)
        (sparse_dir / "0" / "images.txt").write_text("# fake model\n")
        ok = _accepted_candidate()
        return ReconstructionResult(points=ok.points, camera_poses=ok.camera_poses,
                                    registration_status="success",
                                    registration_stats={"points": 120, "registered_images": 10,
                                                        "mean_reprojection_error_px": 0.45}), [sparse_dir / "0"], "0"

    monkeypatch.setattr(backend, "_parse_sparse_dir", full_parse)
    result = backend._reconstruct_in_session(items, env={}, gpu_flag="0")
    assert [s for s, _ in steps].count("image_registrator") == 0
    assert len(result.camera_poses) == N_INPUT
    assert "leftover_registration" not in backend.last_run_info


# --------------------------------------------------------------------------- GPU decision wiring
@pytest.fixture
def _clean_gpu_env(monkeypatch):
    monkeypatch.delenv("RE_COLMAP_GPU", raising=False)
    cc._GPU_CACHE.clear()
    yield
    cc._GPU_CACHE.clear()


def test_auto_gpu_detection_is_used_by_the_backend(tmp_path, monkeypatch, _clean_gpu_env):
    monkeypatch.setattr(cc, "detect_colmap_gpu",
                        lambda binary, refresh=False: {"use_gpu": True, "source": "auto",
                                                       "reason": "CUDA build and 5000 MB VRAM free",
                                                       "free_vram_mb": 5000})
    backend, steps, items = _backend_with_script(tmp_path, monkeypatch, candidate_builder=lambda _d: _accepted_candidate())
    # _backend_with_script passed use_gpu=False; construct an auto backend around the same fakes
    auto = cb.ColmapReconstructionBackend(session=backend.session,
                                          colmap_binary=str(tmp_path / "no-colmap"))
    monkeypatch.setattr(auto, "_run_step", backend._run_step)
    monkeypatch.setattr(auto, "_parse_sparse_dir", backend._parse_sparse_dir)
    monkeypatch.setattr(auto, "_parse_model_dir", backend._parse_model_dir)
    assert auto._use_gpu is True
    assert auto._gpu_decision["source"] == "auto"
    auto._reconstruct_in_session(items, env={}, gpu_flag="1")
    extract = next(args for step, args in steps if step == "feature_extractor")
    match = next(args for step, args in steps if step == "exhaustive_matcher")
    # affine/DSP SIFT extraction is CPU-only inside COLMAP; matching uses the detected GPU
    assert extract[extract.index("--FeatureExtraction.use_gpu") + 1] == "0"
    assert match[match.index("--FeatureMatching.use_gpu") + 1] == "1"
    assert auto.last_run_info["gpu"]["use_gpu"] is True


def test_explicit_use_gpu_false_skips_detection_and_runs_cpu(tmp_path, monkeypatch, _clean_gpu_env):
    monkeypatch.setattr(cc, "detect_colmap_gpu", lambda *a, **k: pytest.fail("explicit use_gpu must not probe"))
    backend = cb.ColmapReconstructionBackend(colmap_binary=str(tmp_path / "no-colmap"), use_gpu=False)
    assert backend._use_gpu is False and backend._gpu_decision["source"] == "explicit"


def test_env_override_wins_over_explicit_use_gpu(tmp_path, monkeypatch, _clean_gpu_env):
    monkeypatch.setenv("RE_COLMAP_GPU", "1")
    monkeypatch.setattr(cc, "detect_colmap_gpu",
                        lambda binary, refresh=False: {"use_gpu": True, "source": "env",
                                                       "reason": "RE_COLMAP_GPU=1 (operator override)",
                                                       "free_vram_mb": None})
    backend = cb.ColmapReconstructionBackend(colmap_binary=str(tmp_path / "no-colmap"), use_gpu=False)
    assert backend._use_gpu is True and backend._gpu_decision["source"] == "env"
