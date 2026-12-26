"""Regression tests for the measured dense-MVS performance work.

Measured bottleneck on the 25-camera South Building dense chain: `patch_match_stereo`
was 391 s of the 403 s baseline wall time (97 %). Full-resolution photometric mode
(`geom_consistency=False`, fusion `--input_type photometric`) cut that stage to 147-198 s
while keeping the full resolution and fused cloud (259,099-259,136 vs 259,242-259,262
points, 97.19 % vs 96.95 % sparse coverage). Because there is no ground-truth surface
accuracy check and only one real capture, the library default stays full-quality
geometric consistency and photometric fusion is an explicit opt-in profile; resolution
and source-view caps stay explicit options, never silent defaults.

These tests pin:
  - full-quality geometric mode is the default, with photometric mode explicitly selectable;
  - the product fast tier opts into photometric only explicitly;
  - caps are passed only to an undistorter whose `--help` accepts them;
  - nvidia-smi sampling counts only COLMAP processes and records peak device-memory
    delta (the shared GPU may host unrelated compute apps), flagged as a whole-device
    upper bound in benchmark JSON;
  - the benchmark script filters non-finite fused points and refuses stale depth maps
    that would make COLMAP skip patch_match_stereo;
  - environment sampling records whole-system available RAM and whole-device GPU
    memory before/during/after each run, keeps workload/profile/timings explicit,
    and never attributes whole-device memory to COLMAP.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import reconstruction.dense_pipeline as dp
from reconstruction.dense_pipeline import DenseMVSRun, run_dense_mvs

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeProc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _write_fused_ply(path: Path, n: int = 4) -> None:
    import struct

    header = (
        "ply\r\n"
        "format binary_little_endian 1.0\r\n"
        f"element vertex {n}\r\n"
        "property float x\r\n"
        "property float y\r\n"
        "property float z\r\n"
        "end_header\r\n"
    ).encode("ascii")
    body = b"".join(struct.pack("<fff", float(i), 0.0, 1.0) for i in range(n))
    path.write_bytes(header + body)


def _inputs(tmp_path: Path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    return image_dir, sparse, tmp_path / "ws"


@pytest.fixture()
def capture_env(tmp_path, monkeypatch):
    """Recording fake COLMAP whose stage helps advertise the real 4.2 options."""
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        assert kwargs.get("shell") is False
        assert "QT_QPA_PLATFORM" in kwargs["env"]
        if len(argv) == 3 and argv[2] == "--help":
            if argv[1] == "image_undistorter":
                return _FakeProc(
                    0,
                    "  --image_path arg\n"
                    "  --input_path arg\n"
                    "  --output_path arg\n"
                    "  --max_image_size arg\n"
                    "  --num_patch_match_src_images arg\n",
                    "",
                )
            if argv[1] == "patch_match_stereo":
                return _FakeProc(
                    0,
                    "  --workspace_path arg\n"
                    "  --PatchMatchStereo.geom_consistency arg\n"
                    "  --PatchMatchStereo.use_gpu arg\n",
                    "",
                )
            if argv[1] == "stereo_fusion":
                return _FakeProc(
                    0,
                    "  --workspace_path arg\n"
                    "  --input_type arg\n"
                    "  --output_path arg\n",
                    "",
                )
        if argv[1] == "stereo_fusion":
            out = argv[argv.index("--output_path") + 1]
            _write_fused_ply(Path(out), n=4)
        return _FakeProc(0, "ok", "")

    monkeypatch.setattr("reconstruction.proc.run_owned", fake_run)
    monkeypatch.setattr(dp.shutil, "which", lambda name: f"C:/fake/{name}.exe")
    return calls


def _exec_calls(calls):
    return [c for c in calls if not (len(c) > 2 and c[2] == "--help")]


class TestQualityPolicy:
    def test_default_dense_run_uses_full_quality_geometric_mode(self, capture_env, tmp_path):
        image_dir, sparse, ws = _inputs(tmp_path)
        run = run_dense_mvs(
            image_dir=image_dir,
            sparse_model_dir=sparse,
            workspace=ws,
            binary="colmap",
        )
        steps = _exec_calls(capture_env)
        pm = next(c for c in steps if c[1] == "patch_match_stereo")
        fusion = next(c for c in steps if c[1] == "stereo_fusion")
        assert pm[pm.index("--PatchMatchStereo.geom_consistency") + 1] == "true"
        assert fusion[fusion.index("--input_type") + 1] == "geometric"
        assert run.geom_consistency is True

    def test_photometric_mode_is_explicit_opt_in(self, capture_env, tmp_path):
        image_dir, sparse, ws = _inputs(tmp_path)
        run = run_dense_mvs(
            image_dir=image_dir,
            sparse_model_dir=sparse,
            workspace=ws,
            binary="colmap",
            geom_consistency=False,
        )
        steps = _exec_calls(capture_env)
        pm = next(c for c in steps if c[1] == "patch_match_stereo")
        fusion = next(c for c in steps if c[1] == "stereo_fusion")
        assert pm[pm.index("--PatchMatchStereo.geom_consistency") + 1] == "false"
        assert fusion[fusion.index("--input_type") + 1] == "photometric"
        assert run.geom_consistency is False

    def test_vertical_slice_defaults_keep_full_res_and_full_quality(self):
        from engine.pipeline.vertical_slice import VerticalSliceOptions

        o = VerticalSliceOptions()
        assert o.dense_geom_consistency is True
        assert o.dense_max_image_size is None
        assert o.dense_num_src_images is None

    def test_product_fast_tier_opts_into_photometric_explicitly(self):
        import ast

        tree = ast.parse((ROOT / "apps" / "api" / "jobs.py").read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_dense_quality_options")
        returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
        dicts = [n.value for n in returns if isinstance(n.value, ast.Dict)]
        assert len(dicts) == 2
        parsed = [
            {k.value: v.value for k, v in zip(d.keys, d.values) if isinstance(k, ast.Constant)}
            for d in dicts
        ]
        full = next(p for p in parsed if set(p) == {"dense_geom_consistency"})
        fast = next(p for p in parsed if "dense_max_image_size" in p)
        assert full == {"dense_geom_consistency": True}
        assert fast["dense_geom_consistency"] is False
        assert fast["dense_max_image_size"] == 800
        assert fast["dense_num_src_images"] == 4



class TestCapPlumbing:
    def test_caps_passed_only_when_undistorter_help_accepts(self, capture_env, tmp_path):
        image_dir, sparse, ws = _inputs(tmp_path)
        run_dense_mvs(
            image_dir=image_dir,
            sparse_model_dir=sparse,
            workspace=ws,
            binary="colmap",
            max_image_size=512,
            num_src_images=3,
        )
        steps = _exec_calls(capture_env)
        undistort = next(c for c in steps if c[1] == "image_undistorter")
        assert undistort[undistort.index("--max_image_size") + 1] == "512"
        assert undistort[undistort.index("--num_patch_match_src_images") + 1] == "3"

    def test_caps_not_passed_when_help_lacks_them(self, tmp_path, monkeypatch):
        image_dir, sparse, ws = _inputs(tmp_path)
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(list(argv))
            if len(argv) == 3 and argv[2] == "--help":
                if argv[1] == "image_undistorter":
                    return _FakeProc(0, "  --image_path arg\n", "")
                if argv[1] == "patch_match_stereo":
                    return _FakeProc(0, "  --PatchMatchStereo.geom_consistency arg\n", "")
                if argv[1] == "stereo_fusion":
                    return _FakeProc(0, "  --input_type arg\n  --output_path arg\n", "")
            if argv[1] == "stereo_fusion":
                _write_fused_ply(Path(argv[argv.index("--output_path") + 1]), n=4)
            return _FakeProc(0, "", "")

        monkeypatch.setattr("reconstruction.proc.run_owned", fake_run)
        monkeypatch.setattr(dp.shutil, "which", lambda name: f"C:/fake/{name}.exe")
        run_dense_mvs(
            image_dir=image_dir,
            sparse_model_dir=sparse,
            workspace=ws,
            binary="colmap",
            max_image_size=512,
            num_src_images=3,
        )
        undistort = next(c for c in _exec_calls(calls) if c[1] == "image_undistorter")
        assert "--max_image_size" not in undistort
        assert "--num_patch_match_src_images" not in undistort


class TestGpuInstrumentation:
    def test_nvidia_sample_counts_only_colmap_processes(self, monkeypatch):
        monkeypatch.setattr(dp.shutil, "which", lambda name: "C:/fake/nvidia-smi.exe")

        def fake_subprocess_run(argv, **kwargs):
            joined = " ".join(argv)
            if "query-compute-apps" in joined:
                return _FakeProc(
                    0,
                    "36740, C:\\Apps\\ChatGPT.exe\n"
                    "37636, C:\\Tools\\colmap-extracted\\bin\\colmap.exe\n"
                    "31192, C:\\Python314\\python.exe\n",
                    "",
                )
            if "query-gpu=memory.used" in joined:
                return _FakeProc(0, "125\n", "")
            raise AssertionError(f"unexpected argv {argv}")

        monkeypatch.setattr(dp.subprocess, "run", fake_subprocess_run)
        assert dp._nvidia_sample() == (1, 125.0, True)

    def test_sample_gpu_during_reports_colmap_and_peak_delta(self, monkeypatch):
        samples = [
            (0, 100.0, True),   # baseline before the stage
            (1, 180.0, True),
            (1, 240.0, True),
        ]
        state = {"i": 0}

        def fake_sample():
            i = min(state["i"], len(samples) - 1)
            state["i"] += 1
            return samples[i]

        monkeypatch.setattr(dp, "_nvidia_sample", fake_sample)

        def run_fn():
            import time

            time.sleep(0.03)
            return "done"

        result, (device, apps, peak_delta, baseline) = dp._sample_gpu_during(
            run_fn, interval_s=0.01
        )
        assert result == "done"
        assert "colmap" in device.lower() and device.startswith("cuda")
        assert apps == 1
        assert peak_delta == pytest.approx(140.0)
        assert baseline == pytest.approx(100.0)

    def test_sample_gpu_during_without_colmap_is_cpu(self, monkeypatch):
        monkeypatch.setattr(dp, "_nvidia_sample", lambda: (0, 50.0, True))
        result, (device, apps, peak_delta, baseline) = dp._sample_gpu_during(lambda: 1, interval_s=0.01)
        assert result == 1
        assert device.startswith("cpu")
        assert apps == 0
        assert peak_delta == pytest.approx(0.0)
        assert baseline == pytest.approx(50.0)

    def test_sample_gpu_during_unavailable_is_unknown(self, monkeypatch):
        monkeypatch.setattr(dp, "_nvidia_sample", lambda: (0, None, False))
        result, (device, apps, peak_delta, baseline) = dp._sample_gpu_during(lambda: 1, interval_s=0.01)
        assert result == 1
        assert device == "unknown (nvidia-smi unavailable)"
        assert apps == 0
        assert peak_delta is None and baseline is None

    def test_run_facts_include_device_and_peak_memory_fields(self):
        run = DenseMVSRun(
            fused_ply_path="fused.ply",
            n_fused_points=4,
            stage_durations_s={},
            geom_consistency=False,
            use_gpu=None,
            stereo_device="cuda (1 colmap compute app observed)",
            stereo_compute_app_count=1,
            peak_gpu_memory_mb=115.0,
            gpu_memory_baseline_mb=10.0,
        )
        d = run.to_dict()
        assert d["stereo_device"] == "cuda (1 colmap compute app observed)"
        assert d["stereo_compute_app_count"] == 1
        assert d["peak_gpu_memory_mb"] == 115.0
        assert d["peak_gpu_memory_mb_scope"] == "whole_device_upper_bound"
        assert "unrelated GPU" in d["peak_gpu_memory_mb_note"]
        assert d["gpu_memory_baseline_mb"] == 10.0
        assert d["geom_consistency"] is False


class TestBenchmarkScript:
    def test_coverage_metrics_count_and_exclude_non_finite_points(self):
        mod = _load_script("dense_cap_experiment")
        sparse = np.asarray([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
        dense = np.asarray([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (np.nan, 0.0, 0.0)])
        cov = mod.compute_coverage(sparse, dense)
        assert cov["dense_points"] == 3
        assert cov["dense_finite_points"] == 2
        assert cov["dense_nonfinite_points"] == 1
        assert cov["sparse_covered_1pct"] == 1.0
        assert cov["dense_to_sparse_median_gauge"] == 0.0

    def test_coverage_metrics_reject_all_non_finite_dense(self):
        mod = _load_script("dense_cap_experiment")
        sparse = np.asarray([(0.0, 0.0, 0.0)])
        dense = np.asarray([(np.nan, 0.0, 0.0)])
        with pytest.raises(ValueError, match="finite dense points"):
            mod.compute_coverage(sparse, dense)

    def test_cloud_comparison_reports_retention_and_distances(self):
        mod = _load_script("dense_cap_experiment")
        ref = np.asarray([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
        cand = np.asarray([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (np.nan, 0.0, 0.0)])
        cmp = mod.compute_cloud_comparison(ref, cand)
        assert cmp["reference_points"] == 3
        assert cmp["candidate_points"] == 2
        assert cmp["point_retention_ratio"] == round(2 / 3, 4)
        assert cmp["reference_to_candidate"]["median_gauge"] == 0.0
        assert cmp["candidate_to_reference"]["median_gauge"] == 0.0
        assert "not ground-truth surface error" in cmp["note"]

    def test_cloud_comparison_rejects_empty_cloud(self):
        mod = _load_script("dense_cap_experiment")
        with pytest.raises(ValueError, match="cannot compare clouds"):
            mod.compute_cloud_comparison(np.zeros((1, 3)), np.empty((0, 3)))

    def test_stale_stereo_outputs_detect_and_clear_without_touching_inputs(self, tmp_path):
        mod = _load_script("dense_cap_experiment")
        ws = tmp_path / "ws"
        depth = ws / "dense" / "stereo" / "depth_maps"
        depth.mkdir(parents=True)
        (depth / "a.depth").write_bytes(b"x")
        fused = ws / "dense" / "fused.ply"
        fused.write_bytes(b"ply")
        keep = tmp_path / "images" / "a.jpg"
        keep.parent.mkdir()
        keep.write_bytes(b"jpg")

        stale = mod.stale_stereo_outputs(ws)
        assert depth in stale and fused in stale
        removed = mod.clear_stale_stereo_outputs(ws)
        assert str(depth) in removed and str(fused) in removed
        assert mod.stale_stereo_outputs(ws) == []
        assert keep.is_file()

    def test_main_refuses_stale_workspace_without_clean(self, tmp_path, monkeypatch):
        mod = _load_script("dense_cap_experiment")
        ws = tmp_path / "ws"
        fused = ws / "dense" / "fused.ply"
        fused.parent.mkdir(parents=True)
        fused.write_bytes(b"ply")

        called = []
        import reconstruction.dense_pipeline as dense_pipeline

        monkeypatch.setattr(
            dense_pipeline,
            "run_dense_mvs",
            lambda **kw: called.append(kw),
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "dense_cap_experiment.py",
                "--images", str(tmp_path / "images"),
                "--model", str(tmp_path / "model"),
                "--workspace", str(ws),
                "--out", str(tmp_path / "out.json"),
            ],
        )
        assert mod.main() == 2
        assert not called

    def test_benchmark_json_flags_peak_gpu_memory_as_whole_device_upper_bound(
        self, tmp_path, monkeypatch
    ):
        mod = _load_script("dense_cap_experiment")
        model = tmp_path / "model"
        model.mkdir()
        (model / "points3D.txt").write_text(
            "# header\n1 0 0 0 255 0 0 0.1 1 0\n2 1 0 0 255 0 0 0.1 1 0\n",
            encoding="utf-8",
        )
        images = tmp_path / "images"
        images.mkdir()
        calls = []

        def fake_run(**kwargs):
            calls.append(kwargs)
            ws = Path(kwargs["workspace"])
            fused = ws / "dense" / "fused.ply"
            fused.parent.mkdir(parents=True, exist_ok=True)
            _write_fused_ply(fused, n=2)
            return DenseMVSRun(
                fused_ply_path=str(fused),
                n_fused_points=2,
                stage_durations_s={"patch_match_stereo": 1.0},
                geom_consistency=kwargs["geom_consistency"],
                use_gpu=None,
                peak_gpu_memory_mb=115.0,
                gpu_memory_baseline_mb=10.0,
            )

        import reconstruction.dense_pipeline as dense_pipeline

        monkeypatch.setattr(dense_pipeline, "run_dense_mvs", fake_run)

        def fake_sample():
            return {
                "sampled_at_epoch_s": 1.0,
                "system_ram_total_mb": 16000.0,
                "system_ram_available_mb": 1000.0,
                "system_ram_source": "test",
                "gpu_source": "nvidia-smi",
                "gpu_name": "Test GPU",
                "gpu_total_mb": 6141.0,
                "gpu_used_mb": 100.0,
                "gpu_free_mb": 6000.0,
                "compute_apps_total": 1,
                "colmap_compute_apps": 0,
                "measurement_scope": "test whole-system snapshot; not COLMAP-only usage",
            }

        monkeypatch.setattr(mod, "sample_environment", fake_sample)

        def run_case(extra_args, name):
            ws = tmp_path / name
            out = tmp_path / f"{name}.json"
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "dense_cap_experiment.py",
                    "--images", str(images),
                    "--model", str(model),
                    "--workspace", str(ws),
                    "--out", str(out),
                    *extra_args,
                ],
            )
            assert mod.main() == 0
            return __import__("json").loads(out.read_text(encoding="utf-8"))

        report = run_case([
            "--fixture-label", "unit_fixture",
            "--run-label", "full_ambient",
            "--load-label", "ambient",
            "--load-note", "no controlled load added",
        ], "full_ws")
        assert calls[-1]["geom_consistency"] is True
        assert report["cap"]["quality_profile"] == "full"
        assert report["workload"]["fixture_label"] == "unit_fixture"
        assert report["workload"]["quality_profile"] == "full"
        assert report["workload"]["sparse_points"] == 2
        assert report["run_context"]["run_label"] == "full_ambient"
        assert report["run_context"]["load_label"] == "ambient"
        assert report["run_context"]["load_note"] == "no controlled load added"
        assert report["timings"]["wall_s"] == report["wall_s"]
        assert report["timings"]["stage_durations_s"]["patch_match_stereo"] == 1.0
        env = report["environment"]
        assert set(env) == {"before", "during", "after"}
        for snapshot in (env["before"], env["after"]):
            assert "system_ram_available_mb" in snapshot
            assert "gpu_used_mb" in snapshot
            assert "gpu_free_mb" in snapshot
            assert "not COLMAP-only" in snapshot["measurement_scope"]
        assert "sample_count" in env["during"]
        assert report["gpu_memory_measurement"]["environment_memory_scope"] == "whole_system_and_whole_device"
        assert "cannot attribute" in report["gpu_memory_measurement"]["environment_memory_note"]
        assert report["dense_run"]["peak_gpu_memory_mb"] == 115.0
        assert report["dense_run"]["peak_gpu_memory_mb_scope"] == "whole_device_upper_bound"
        assert "unrelated GPU" in report["dense_run"]["peak_gpu_memory_mb_note"]
        assert report["gpu_memory_measurement"]["peak_gpu_memory_mb_scope"] == "whole_device_upper_bound"
        assert "unrelated GPU" in report["gpu_memory_measurement"]["peak_gpu_memory_mb_note"]

        photo = run_case(["--geom-consistency", "0", "--load-label", "controlled"], "photometric_ws")
        assert calls[-1]["geom_consistency"] is False
        assert calls[-1]["stereo_num_iterations"] is None
        assert photo["cap"]["quality_profile"] == "photometric"
        assert photo["cap"]["stereo_num_iterations"] is None
        assert photo["workload"]["quality_profile"] == "photometric"
        assert photo["workload"]["stereo_num_iterations"] is None
        assert photo["run_context"]["load_label"] == "controlled"
        assert photo["cloud_comparison"] is None

        iter_photo = run_case(
            ["--geom-consistency", "0", "--stereo-num-iterations", "3"],
            "photometric_3iter_ws",
        )
        assert calls[-1]["geom_consistency"] is False
        assert calls[-1]["stereo_num_iterations"] == 3
        assert iter_photo["cap"]["stereo_num_iterations"] == 3
        assert "num_iterations=3" in iter_photo["cap"]["quality_profile_role"]
        assert iter_photo["workload"]["stereo_num_iterations"] == 3


class TestEnvironmentSampling:
    def test_parse_compute_apps_counts_all_and_colmap_only(self):
        mod = _load_script("dense_cap_experiment")
        total, colmap = mod.parse_compute_apps(
            "101, C:\\Apps\\ChatGPT.exe, 50\n"
            "202, C:\\Tools\\colmap-extracted\\bin\\colmap.exe, 900\n"
            "303, C:\\Python314\\python.exe, 200\n"
        )
        assert total == 3
        assert colmap == 1
        assert mod.parse_compute_apps("\n") == (0, 0)

    def test_sample_environment_records_whole_system_and_device(self, monkeypatch):
        mod = _load_script("dense_cap_experiment")
        monkeypatch.setattr(
            mod,
            "read_system_memory_mb",
            lambda: {"total_mb": 16000.0, "available_mb": 1200.5, "source": "psutil"},
        )
        monkeypatch.setattr(
            mod,
            "query_gpu_environment",
            lambda: {
                "gpu_source": "nvidia-smi",
                "gpu_name": "Test GPU",
                "gpu_total_mb": 6141.0,
                "gpu_used_mb": 4800.0,
                "gpu_free_mb": 1341.0,
                "compute_apps_total": 4,
                "colmap_compute_apps": 1,
            },
        )
        snap = mod.sample_environment()
        assert snap["system_ram_total_mb"] == 16000.0
        assert snap["system_ram_available_mb"] == 1200.5
        assert snap["system_ram_source"] == "psutil"
        assert snap["gpu_used_mb"] == 4800.0
        assert snap["compute_apps_total"] == 4
        assert snap["colmap_compute_apps"] == 1
        assert "not COLMAP-only" in snap["measurement_scope"]

    def test_environment_sampling_degrades_to_none_when_probes_fail(self, monkeypatch):
        mod = _load_script("dense_cap_experiment")
        monkeypatch.setattr(
            mod,
            "read_system_memory_mb",
            lambda: {"total_mb": None, "available_mb": None, "source": "unavailable"},
        )
        monkeypatch.setattr(
            mod,
            "query_gpu_environment",
            lambda: {
                "gpu_source": "unavailable",
                "gpu_name": None,
                "gpu_total_mb": None,
                "gpu_used_mb": None,
                "gpu_free_mb": None,
                "compute_apps_total": None,
                "colmap_compute_apps": None,
            },
        )
        snap = mod.sample_environment()
        assert snap["system_ram_available_mb"] is None
        assert snap["gpu_used_mb"] is None
        assert snap["gpu_source"] == "unavailable"

    def test_summarize_samples_reports_min_ram_and_max_gpu_with_timeline(self):
        mod = _load_script("dense_cap_experiment")
        samples = [
            {"sampled_at_epoch_s": 10.0, "system_ram_available_mb": 900.0, "gpu_used_mb": 300.0,
             "gpu_free_mb": 5800.0, "compute_apps_total": 2, "colmap_compute_apps": 1},
            {"sampled_at_epoch_s": 12.0, "system_ram_available_mb": 400.0, "gpu_used_mb": 1500.0,
             "gpu_free_mb": 4600.0, "compute_apps_total": 5, "colmap_compute_apps": 1},
            {"sampled_at_epoch_s": 14.0, "system_ram_available_mb": 700.0, "gpu_used_mb": 1200.0,
             "gpu_free_mb": 4900.0, "compute_apps_total": 4, "colmap_compute_apps": 1},
        ]
        summary = mod.summarize_environment_samples(samples)
        assert summary["sample_count"] == 3
        assert summary["min_system_ram_available_mb"] == 400.0
        assert summary["max_gpu_used_mb"] == 1500.0
        assert summary["min_gpu_free_mb"] == 4600.0
        assert summary["max_compute_apps_total"] == 5
        assert summary["max_colmap_compute_apps"] == 1
        assert [s["t_s"] for s in summary["samples"]] == [0.0, 2.0, 4.0]

    def test_run_with_environment_sampling_records_before_during_after(self, monkeypatch):
        mod = _load_script("dense_cap_experiment")
        snapshots = iter(
            [
                {"sampled_at_epoch_s": 100.0, "system_ram_available_mb": 1000.0,
                 "gpu_used_mb": 100.0, "gpu_free_mb": 6000.0,
                 "compute_apps_total": 1, "colmap_compute_apps": 0},
                {"sampled_at_epoch_s": 101.0, "system_ram_available_mb": 500.0,
                 "gpu_used_mb": 900.0, "gpu_free_mb": 5200.0,
                 "compute_apps_total": 3, "colmap_compute_apps": 1},
                {"sampled_at_epoch_s": 103.0, "system_ram_available_mb": 800.0,
                 "gpu_used_mb": 200.0, "gpu_free_mb": 5900.0,
                 "compute_apps_total": 2, "colmap_compute_apps": 0},
                {"sampled_at_epoch_s": 103.5, "system_ram_available_mb": 900.0,
                 "gpu_used_mb": 150.0, "gpu_free_mb": 5950.0,
                 "compute_apps_total": 2, "colmap_compute_apps": 0},
            ]
        )

        def fake_sample():
            try:
                return next(snapshots)
            except StopIteration:
                return {"sampled_at_epoch_s": 104.0, "system_ram_available_mb": 950.0,
                        "gpu_used_mb": 120.0, "gpu_free_mb": 5980.0,
                        "compute_apps_total": 1, "colmap_compute_apps": 0}

        monkeypatch.setattr(mod, "sample_environment", fake_sample)

        def run_fn():
            import time

            time.sleep(0.04)
            return "result"

        result, env, timing = mod.run_with_environment_sampling(run_fn, interval_s=0.01)
        assert result == "result"
        assert env["before"]["system_ram_available_mb"] == 1000.0
        assert env["during"]["sample_count"] >= 1
        assert env["after"]["sampled_at_epoch_s"] >= 103.0
        assert "samples" in env["during"]
        assert set(timing) == {
            "run_s", "sampling_overhead_s", "total_s",
            "before_sample_s", "after_sample_s", "sampler_join_s",
        }
        assert timing["run_s"] >= 0.03
        assert timing["sampling_overhead_s"] >= 0.0

    def test_wall_s_timer_excludes_before_and_after_environment_samples(
        self, tmp_path, monkeypatch
    ):
        import json
        import time

        mod = _load_script("dense_cap_experiment")
        model = tmp_path / "model"
        model.mkdir()
        (model / "points3D.txt").write_text(
            "# header\n1 0 0 0 255 0 0 0.1 1 0\n2 1 0 0 255 0 0 0.1 1 0\n",
            encoding="utf-8",
        )
        images = tmp_path / "images"
        images.mkdir()

        def slow_sample():
            time.sleep(0.08)
            return {
                "sampled_at_epoch_s": 1.0,
                "system_ram_total_mb": 16000.0,
                "system_ram_available_mb": 1000.0,
                "system_ram_source": "test",
                "gpu_source": "nvidia-smi",
                "gpu_name": "Test GPU",
                "gpu_total_mb": 6141.0,
                "gpu_used_mb": 100.0,
                "gpu_free_mb": 6000.0,
                "compute_apps_total": 1,
                "colmap_compute_apps": 0,
                "measurement_scope": "test whole-system snapshot; not COLMAP-only usage",
            }

        def fake_run(**kwargs):
            time.sleep(0.02)
            ws = Path(kwargs["workspace"])
            fused = ws / "dense" / "fused.ply"
            fused.parent.mkdir(parents=True, exist_ok=True)
            _write_fused_ply(fused, n=2)
            return DenseMVSRun(
                fused_ply_path=str(fused),
                n_fused_points=2,
                stage_durations_s={"patch_match_stereo": 0.02},
                geom_consistency=kwargs["geom_consistency"],
                use_gpu=None,
            )

        import reconstruction.dense_pipeline as dense_pipeline

        monkeypatch.setattr(dense_pipeline, "run_dense_mvs", fake_run)
        monkeypatch.setattr(mod, "sample_environment", slow_sample)
        out = tmp_path / "timing.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "dense_cap_experiment.py",
                "--images", str(images),
                "--model", str(model),
                "--workspace", str(tmp_path / "ws"),
                "--out", str(out),
            ],
        )
        assert mod.main() == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        # run_dense_mvs took ~0.02 s. The before + after environment samples each slept 0.08 s
        # and must not inflate wall_s; their cost is recorded as sampling_overhead_s.
        assert 0.015 <= report["wall_s"] < 0.075
        assert report["sampling_overhead_s"] >= 0.15
        assert report["timings"]["wall_s"] == report["wall_s"]
        assert report["timings"]["sampling_overhead_s"] == report["sampling_overhead_s"]
        assert report["timings"]["environment_sampling"]["wall_scope"] == "run_dense_mvs_only"
        assert report["timings"]["environment_sampling"]["before_sample_s"] >= 0.07
        assert report["timings"]["environment_sampling"]["after_sample_s"] >= 0.07
        assert "excludes the synchronous before/after samples" in report["run_context"]["note"]

    def test_contention_benchmark_json_keeps_profiles_and_conditions_separate(self):
        import json

        path = ROOT / "docs" / "benchmarks" / "dense_environment_contention_south_building_25cam.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["load_conditions"]["true_idle_available"] is False
        assert data["load_conditions"]["companion_script"] == "scripts/dense_load_companion.py"
        expected = {
            "ambient_full": ("full", "ambient_other_agents_active"),
            "ambient_photometric": ("photometric", "ambient_other_agents_active"),
            "controlled_load_full": ("full", "controlled_concurrent_load"),
            "controlled_load_photometric": ("photometric", "controlled_concurrent_load"),
        }
        assert set(data["runs"]) == set(expected)
        for key, (profile, load_label) in expected.items():
            run = data["runs"][key]
            assert run["cap"]["quality_profile"] == profile
            assert run["workload"]["quality_profile"] == profile
            assert run["run_context"]["load_label"] == load_label
            env = run["environment"]
            assert set(env) == {"before", "during", "after"}
            for snapshot in (env["before"], env["after"]):
                assert snapshot["system_ram_available_mb"] is not None
                assert snapshot["gpu_used_mb"] is not None
                assert "not COLMAP-only" in snapshot["measurement_scope"]
            for field in (
                "sample_count", "min_system_ram_available_mb", "max_gpu_used_mb",
                "min_gpu_free_mb", "max_compute_apps_total", "max_colmap_compute_apps", "samples",
            ):
                assert field in env["during"]
            assert run["gpu_memory_measurement"]["peak_gpu_memory_mb_scope"] == "whole_device_upper_bound"
            assert "not COLMAP-only" in run["gpu_memory_measurement"]["peak_gpu_memory_mb_note"]
            assert run["gpu_memory_measurement"]["environment_memory_scope"] == "whole_system_and_whole_device"
            assert run["timings"]["wall_s"] == run["wall_s"]
            assert "patch_match_stereo" in run["timings"]["stage_durations_s"]
        assert set(data["comparisons"]["full_profile_512px_3src"]) == {"ambient", "controlled_load"}
        assert set(data["comparisons"]["photometric_profile_512px_3src"]) == {"ambient", "controlled_load"}
        full = data["comparisons"]["full_profile_512px_3src"]
        photo = data["comparisons"]["photometric_profile_512px_3src"]
        assert full["ambient"]["dense_points"] != photo["ambient"]["dense_points"]


class TestCancellationBenchmark:
    def test_patch_match_detection_excludes_help_probe(self, monkeypatch):
        mod = _load_script("dense_cancel_benchmark")
        monkeypatch.setattr(
            mod, "process_cmdline",
            lambda pid: "colmap patch_match_stereo --help",
        )
        assert mod.is_patch_match_pid(1) is False
        monkeypatch.setattr(
            mod, "process_cmdline",
            lambda pid: "colmap patch_match_stereo --workspace_path ws --PatchMatchStereo.geom_consistency true",
        )
        assert mod.is_patch_match_pid(2) is True
        monkeypatch.setattr(mod, "process_cmdline", lambda pid: "colmap image_undistorter --image_path x")
        assert mod.is_patch_match_pid(3) is False

    def test_summarize_runs_reads_nested_timings_and_reports_stopped(self):
        mod = _load_script("dense_cancel_benchmark")
        runs = [
            {
                "scenario": "cancel", "run_label": "cancel_01", "all_owned_stopped": True,
                "outcome": {"type": "DenseMVSRunError"},
                "timings": {
                    "child_gone_after_request_s": 0.5,
                    "worker_return_after_request_s": 0.9,
                    "child_gone_to_worker_return_s": 0.4,
                },
            },
            {
                "scenario": "cancel", "run_label": "cancel_02", "all_owned_stopped": True,
                "outcome": {"type": "DenseMVSRunError"},
                "timings": {
                    "child_gone_after_request_s": 0.7,
                    "worker_return_after_request_s": 1.1,
                    "child_gone_to_worker_return_s": 0.4,
                },
            },
            {
                "scenario": "timeout", "run_label": "timeout_01", "all_owned_stopped": True,
                "outcome": {"type": "DenseMVSRunError"},
                "timings": {
                    "child_gone_after_timeout_est_s": 0.8,
                    "worker_return_after_timeout_est_s": 1.2,
                    "child_gone_to_worker_return_s": 0.4,
                },
            },
        ]
        summary = mod.summarize_runs(runs)
        assert summary["cancel"]["runs"] == 2
        assert summary["cancel"]["child_gone_s"] == {
            "count": 2, "min_s": 0.5, "median_s": 0.6, "max_s": 0.7,
        }
        assert summary["cancel"]["worker_return_s"]["max_s"] == 1.1
        assert summary["cancel"]["all_owned_stopped"] is True
        assert summary["timeout"]["runs"] == 1
        assert summary["timeout"]["child_gone_s"]["min_s"] == 0.8
        assert summary["timeout"]["all_owned_stopped"] is True

    def test_cancel_benchmark_refuses_dirty_workspace_without_clean(self, tmp_path):
        from types import SimpleNamespace

        mod = _load_script("dense_cancel_benchmark")
        workroot = tmp_path / "work"
        dirty = workroot / "cancel_01"
        dirty.mkdir(parents=True)
        (dirty / "old.txt").write_text("x", encoding="utf-8")
        with pytest.raises(RuntimeError, match="not empty"):
            mod.run_one(SimpleNamespace(clean=False), "cancel", 1, workroot)

    def test_iteration_benchmark_json_records_override_quality_and_probe_iterations(self):
        import json

        path = ROOT / "docs" / "benchmarks" / "dense_iterations_south_building_25cam.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["workload"]["cap"]["geom_consistency"] is False
        assert data["workload"]["cap"]["quality_profile"] == "photometric"
        assert data["profile_change"]["default"] is None
        assert data["profile_change"]["measured_candidate"] == 3
        assert set(data["runs"]) == {
            "base_01_default_5", "base_02_default_5",
            "iter3_01_optin_3", "iter3_02_optin_3",
        }
        for key, run in data["runs"].items():
            assert run["cap"]["max_image_size"] == 512
            assert run["cap"]["num_src_images"] == 3
            assert run["cap"]["geom_consistency"] is False
            expected_iter = None if key.startswith("base_") else 3
            assert run["cap"]["stereo_num_iterations"] == expected_iter
            assert run["workload"]["stereo_num_iterations"] == expected_iter
            assert run["dense_run"]["stereo_num_iterations"] == expected_iter
            assert run["coverage"]["dense_nonfinite_points"] == 0
            assert "during" in run["environment"] and "samples" in run["environment"]["during"]
            assert run["dense_run"]["peak_gpu_memory_mb_scope"] == "whole_device_upper_bound"
        for key in ("base_02_default_5", "iter3_01_optin_3", "iter3_02_optin_3"):
            cmp = data["runs"][key]["cloud_comparison"]
            assert cmp["reference_points"] == data["runs"]["base_01_default_5"]["coverage"]["dense_points"]
            assert "not ground-truth surface error" in cmp["note"]
            assert "point_retention_ratio" in cmp
            assert set(cmp["reference_to_candidate"]) == {"median_gauge", "p90_gauge", "p99_gauge"}
            assert set(cmp["candidate_to_reference"]) == {"median_gauge", "p90_gauge", "p99_gauge"}
        base = data["comparisons"]["fresh_full_chain_default_5"]
        opt = data["comparisons"]["fresh_full_chain_opt_in_3"]
        assert base["runs"] == 2 and opt["runs"] == 2
        assert base["wall_s_mean"] == round(sum(base["wall_s"]) / 2, 3)
        assert opt["wall_s_mean"] == round(sum(opt["wall_s"]) / 2, 3)
        probe = data["comparisons"]["same_workspace_patch_match_probe"]
        assert probe["summary"]["observed_iterations_per_run"] == {"iter3": 75, "iter5": 125}
        assert probe["summary"]["views"] == 25
        assert len(probe["probe_runs"]) == 4
        assert len(probe["paired_runs"]) == 2
        assert all(p["wall_ratio_iter5_over_iter3"] > 1.0 for p in probe["paired_runs"])
        assert "no demonstrated wall-time speedup" in " ".join(data["limitations"])

    def test_cancel_benchmark_json_records_repeats_stop_and_environment(self):
        import json

        path = ROOT / "docs" / "benchmarks" / "dense_cancel_south_building_25cam.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["workload"]["quality_profile"] == "full"
        assert data["workload"]["max_image_size"] == 512
        assert data["workload"]["num_src_images"] == 3
        assert data["workload"]["repeats_per_scenario"] == 3
        assert "not COLMAP-only" in data["measurement_definition"]["resource_scope"]
        assert "no unrelated process" in data["measurement_definition"]["kill_scope"]
        assert "terminate_job_procs" in data["runs"][0]["call_path"]
        assert len(data["runs"]) == 6
        expected = {
            "cancel_01": "cancel", "cancel_02": "cancel", "cancel_03": "cancel",
            "timeout_01": "timeout", "timeout_02": "timeout", "timeout_03": "timeout",
        }
        assert {r["run_label"]: r["scenario"] for r in data["runs"]} == expected
        for run in data["runs"]:
            assert run["all_owned_stopped"] is True
            assert run["owned_pids_after"] == []
            assert run["worker_alive_after"] is False
            assert run["all_tracked_pids_gone"] is True
            assert run["outcome"]["type"] == "DenseMVSRunError"
            env = run["environment"]
            for key in ("before", "during", "at_cancel_request", "after_worker_return", "after"):
                assert key in env
            for snapshot in (env["before"], env["after"]):
                assert snapshot["system_ram_available_mb"] is not None
                assert snapshot["gpu_used_mb"] is not None
                assert "not COLMAP-only" in snapshot["measurement_scope"]
            assert {
                "sample_count", "min_system_ram_available_mb", "max_gpu_used_mb",
                "min_gpu_free_mb", "samples",
            } <= set(env["during"])
            if run["scenario"] == "cancel":
                timings = run["timings"]
                assert timings["child_gone_after_request_s"] >= 0
                assert timings["worker_return_after_request_s"] >= timings["child_gone_after_request_s"] - 0.05
                assert run["active_before_request_s"] is not None
                assert "timeout_boundary_est_s" not in [k for k, v in run.items() if v is not None and k == "timeout_boundary_est_s"]
            else:
                timings = run["timings"]
                assert timings["child_gone_after_timeout_est_s"] >= 0
                assert timings["worker_return_after_timeout_est_s"] >= timings["child_gone_after_timeout_est_s"] - 0.05
                assert run["timeout_boundary_est_s"] is not None
                assert "0.5 s" in run["timeout_timing_note"]
        summary = data["summary"]
        for scenario in ("cancel", "timeout"):
            assert summary[scenario]["runs"] == 3
            assert summary[scenario]["child_gone_s"]["count"] == 3
            assert summary[scenario]["worker_return_s"]["count"] == 3
            assert summary[scenario]["all_owned_stopped"] is True
            assert summary[scenario]["outcome_types"] == ["DenseMVSRunError"]
        assert "Shared-machine" in " ".join(data["limitations"])
