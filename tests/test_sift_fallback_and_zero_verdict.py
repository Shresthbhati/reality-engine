"""Affine CPU SIFT failing must not cost multi-view; a run that placed nothing is never a clean ACCEPT."""
import subprocess

from engine.pipeline import world_delta as wd
from reconstruction.backend import colmap_backend as cb
from reconstruction.backend.colmap_config import ColmapConfig


def _backend(**cfg):
    return cb.ColmapReconstructionBackend(colmap_binary="/nowhere/colmap", config=ColmapConfig(**cfg))


def test_failed_affine_extraction_falls_back_to_standard_sift_on_gpu(monkeypatch):
    calls = []

    def run(step, args, env):
        calls.append(args)
        if "--SiftExtraction.estimate_affine_shape" in args:
            raise cb.ReconstructionStepError(step, subprocess.CompletedProcess(args, 137, "", "killed"), args)

    b = _backend(use_gpu=True)
    monkeypatch.setattr(b, "_run_step", run)
    assert b._extract_features(["--database_path", "db"], {}, "1") == "1"   # flag for the matcher
    assert len(calls) == 2 and "--SiftExtraction.estimate_affine_shape" not in calls[1]
    assert calls[1][-2:] == ["--FeatureExtraction.use_gpu", "1"]
    assert "exit 137" in b.sift_fallback


def test_unset_use_gpu_is_auto_detected(monkeypatch):
    monkeypatch.setattr(cb, "detect_colmap_gpu", lambda binary: {"use_gpu": True})
    assert _backend()._gpu_flag() == "1"
    assert _backend(use_gpu=False)._gpu_flag() == "0"


def _first(level, registered):
    return wd.compute_delta(None, {"registered_ids": registered, "input_ids": ["a", "b"], "level": level, "points": 1})


def test_zero_placed_is_never_a_clean_accept():
    for delta in (_first(0, []), _first(0, ["a"])):       # level 0 ids are an assumed anchor, not a registration
        d = wd.decide(delta)
        assert d["verdict"] == wd.ACCEPT_WITH_UNCERTAINTY and "0 of 2 photo(s)" in d["uncertainties"][0]
    assert wd.decide(_first(2, ["a", "b"]))["verdict"] == wd.ACCEPT
