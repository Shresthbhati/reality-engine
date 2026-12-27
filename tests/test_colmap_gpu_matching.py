"""Affine SIFT extraction is CPU-only; matching its descriptors on the GPU is opt-in (RE_GPU_MATCHING=1).

Measured on 32 real photographs (496 pairs, RTX 4050): single-threaded CPU matching took ~7 min, GPU matching 19 s."""
import subprocess

import pytest

from reconstruction.backend import colmap_backend as cb
from reconstruction.backend.colmap_config import ColmapConfig


def _backend(monkeypatch, fail=lambda step, args: False):
    b = cb.ColmapReconstructionBackend(colmap_binary="/nowhere/colmap", config=ColmapConfig())
    calls = []

    def run(step, args, env):
        calls.append((step, args))
        if fail(step, args):
            raise cb.ReconstructionStepError(step, subprocess.CompletedProcess(args, 1, "", "CUDA out of memory"), args)

    monkeypatch.setattr(b, "_run_step", run)
    return b, calls


def _device(args):
    return args[args.index("--FeatureMatching.use_gpu") + 1]


def test_affine_descriptors_are_matched_on_the_cpu_by_default(monkeypatch):
    monkeypatch.delenv("RE_GPU_MATCHING", raising=False)
    b, _ = _backend(monkeypatch)
    assert b._extract_features(["--database_path", "db"], {}, "1") == "0"


def test_gpu_matching_is_used_when_asked_for(monkeypatch):
    monkeypatch.setenv("RE_GPU_MATCHING", "1")
    b, calls = _backend(monkeypatch)
    assert b._extract_features(["--database_path", "db"], {}, "1") == "1"
    assert calls[0][1][-2:] == ["--FeatureExtraction.use_gpu", "0"]   # affine SIFT itself is CPU-only
    b._match(["--database_path", "db"], {}, "1")
    assert calls[-1][0] == "exhaustive_matcher" and _device(calls[-1][1]) == "1"
    assert b.matching_fallback is None


def test_failed_gpu_matching_is_retried_on_the_cpu_and_recorded(monkeypatch):
    b, calls = _backend(monkeypatch, fail=lambda step, args: _device(args) == "1")
    b._match(["--database_path", "db"], {}, "1")
    assert [_device(a) for _, a in calls] == ["1", "0"]
    assert "GPU matching failed" in b.matching_fallback


def test_failed_cpu_matching_is_still_an_error(monkeypatch):
    b, calls = _backend(monkeypatch, fail=lambda step, args: True)
    with pytest.raises(cb.ReconstructionStepError):
        b._match(["--database_path", "db"], {}, "0")
    assert len(calls) == 1
