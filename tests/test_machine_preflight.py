"""Machine preflight: eligibility states, no-GPU fallback, missing dependencies/weights, licence gating, probe failures."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from engine.hardware import preflight as pf
from engine.hardware.preflight import EligibilityState as S
from engine.hardware.weight_licenses import WEIGHT_MANIFEST, WeightOption
from engine.multiengine.contract import (
    Availability,
    AvailabilityStatus,
    EngineSpec,
    HardwareRequirement,
    Task,
)


class _NoWeights:
    """Manifest stand-in: every engine loads no learned weights (keeps the older tests about the other gates)."""

    def get(self, key, default=None):
        return ()


@pytest.fixture(autouse=True)
def _no_weights_by_default(monkeypatch):
    monkeypatch.setattr(pf, "WEIGHT_MANIFEST", _NoWeights())


NO_GPU = pf.Gpu("none", detail="nvidia-smi not found")
GPU_6GB = pf.Gpu("present", "NVIDIA GeForce RTX 4050 Laptop GPU", 6141.0, 5800.0, "552.12")


def _machine(gpu=NO_GPU, torch_cuda=None, python="3.12.1"):
    return {
        "os": {"system": "Windows", "release": "11", "machine": "AMD64", "long_paths_enabled": True},
        "python": {"version": python, "virtualenv": True},
        "gpu": pf.asdict(gpu),
        "packages": {"torch": {"present": True, "version": "2.4.0", "cuda_build": torch_cuda}},
        "disk": {"workspace": {"path": "C:/w", "free_gb": 200.0, "total_gb": 500.0}},
        "ram_mb": 16384.0,
    }


def _ok():
    return Availability(AvailabilityStatus.AVAILABLE, "dependency, checkpoint verified", evidence=("ckpt sha ok",))


def _spec(eid="eng", *, probe=_ok, licence="Apache-2.0", commercial=True, gpu_required=False, min_vram=None, deps=()):
    tasks = frozenset({next(iter(Task))})
    hw = HardwareRequirement(gpu_required=gpu_required, cpu_supported=not gpu_required, min_vram_mb=min_vram,
                             measured_source="benchmarks/synthetic.json" if min_vram is not None else "")
    return EngineSpec(eid, eid, "1", tasks, "in", "out", probe, dependencies=deps, hardware=hw, licence=licence,
                      commercial_ok=commercial)


def _blocked(reason="checkpoint missing"):
    return lambda: Availability(AvailabilityStatus.BLOCKED, reason, "download the weights yourself")


# ------------------------------------------------------------------------------------------------ eligibility states


def test_a_verified_cpu_engine_is_eligible_without_a_gpu():
    e = pf.judge_engine(_spec(), _machine(NO_GPU))
    assert e.state is S.ELIGIBLE and e.evidence == ("ckpt sha ok",)


def test_gpu_only_engine_is_unsupported_hardware_without_a_gpu_but_cpu_engines_still_run():
    machine = _machine(NO_GPU)
    assert pf.judge_engine(_spec("gpu_only", gpu_required=True), machine).state is S.UNSUPPORTED_HARDWARE
    assert pf.judge_engine(_spec("cpu_ok"), machine).state is S.ELIGIBLE


def test_missing_weights_is_not_installed_even_though_the_package_imports():
    spec = _spec(probe=_blocked("checkpoint depth.pt not found"), deps=("numpy",))  # numpy imports fine
    e = pf.judge_engine(spec, _machine())
    assert e.state is S.NOT_INSTALLED and "checkpoint" in e.reason and e.remediation and e.missing == ()


def test_missing_dependency_is_listed_and_not_installed():
    spec = _spec(probe=_blocked("dependency not installed"), deps=("definitely_not_a_real_package_xyz>=1",))
    e = pf.judge_engine(spec, _machine())
    assert e.state is S.NOT_INSTALLED and e.missing == ("definitely_not_a_real_package_xyz",)


def test_noncommercial_licence_is_ineligible_before_anything_else_is_checked():
    called = []
    spec = _spec(licence="CC-BY-NC-4.0", commercial=False, probe=lambda: called.append(1))
    e = pf.judge_engine(spec, _machine())
    assert e.state is S.LICENSE_INELIGIBLE and "commercial" in e.reason and not called


def test_noncommercial_licence_is_judged_by_the_probe_when_commercial_use_is_not_required():
    spec = _spec(licence="CC-BY-NC-4.0", commercial=False)
    assert pf.judge_engine(spec, _machine(), commercial=False).state is S.ELIGIBLE


@pytest.mark.parametrize("licence,commercial", [("", True), ("MIT", None)])
def test_unestablished_licence_is_unverified_not_eligible(licence, commercial):
    assert pf.judge_engine(_spec(licence=licence, commercial=commercial), _machine()).state is S.LICENSE_UNVERIFIED


def test_probe_that_raises_or_returns_nonsense_is_probe_failed():
    def boom():
        raise RuntimeError("driver exploded")

    assert pf.judge_engine(_spec(probe=boom), _machine()).state is S.PROBE_FAILED
    assert pf.judge_engine(_spec(probe=lambda: "yes"), _machine()).state is S.PROBE_FAILED


def test_vram_shortfall_is_unsupported_hardware_and_unmeasured_vram_is_not_invented():
    machine = _machine(GPU_6GB)
    assert pf.judge_engine(_spec(gpu_required=True, min_vram=8000), machine).state is S.UNSUPPORTED_HARDWARE
    assert pf.judge_engine(_spec(gpu_required=True, min_vram=4000), machine).state is S.ELIGIBLE
    assert pf.judge_engine(_spec(gpu_required=True, min_vram=None), machine).state is S.ELIGIBLE  # unmeasured: not refused


def test_cpu_build_of_torch_on_a_gpu_machine_is_not_installed_for_a_cuda_engine():
    e = pf.judge_engine(_spec(gpu_required=True), _machine(GPU_6GB, torch_cuda=False))
    assert e.state is S.NOT_INSTALLED and "CPU build" in e.reason


def test_a_failed_gpu_probe_makes_gpu_engines_probe_failed_not_unsupported():
    gpu = pf.Gpu("probe_failed", detail="nvidia-smi exited 9")
    assert pf.judge_engine(_spec(gpu_required=True), _machine(gpu)).state is S.PROBE_FAILED
    assert pf.judge_engine(_spec(), _machine(gpu)).state is S.ELIGIBLE  # a CPU engine does not need the GPU


# ------------------------------------------------------------------------------------------------ nvidia-smi probe


def _smi(stdout="", returncode=0, stderr=""):
    return lambda *a, **k: subprocess.CompletedProcess(a, returncode, stdout, stderr)


def test_no_nvidia_smi_is_none_not_probe_failed():
    assert pf.probe_gpu(find=lambda: None).status == "none"


def test_nvidia_smi_output_is_parsed_into_vram():
    g = pf.probe_gpu(run=_smi("NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 5800, 552.12\n"), find=lambda: "nvidia-smi")
    assert (g.status, g.total_mb, g.free_mb, g.driver) == ("present", 6141.0, 5800.0, "552.12")


@pytest.mark.parametrize("run", [_smi("", 9, "driver mismatch"), _smi("garbage line"), _smi("a, b, c, d")])
def test_nvidia_smi_failure_or_garbage_is_probe_failed(run):
    assert pf.probe_gpu(run=run, find=lambda: "nvidia-smi").status == "probe_failed"


def test_nvidia_smi_that_cannot_run_is_probe_failed():
    def raise_timeout(*a, **k):
        raise subprocess.TimeoutExpired("nvidia-smi", 15)

    assert pf.probe_gpu(run=raise_timeout, find=lambda: "nvidia-smi").status == "probe_failed"


def test_windows_install_locations_are_searched_when_nvidia_smi_is_not_on_path():
    found = pf.find_nvidia_smi(which=lambda n: None, exists=lambda p: p == pf.NVIDIA_SMI_FALLBACKS[1])
    assert found == pf.NVIDIA_SMI_FALLBACKS[1]


# ------------------------------------------------------------------------------------------------ report


def test_report_without_a_gpu_warns_and_still_passes():
    r = pf.run_preflight([_spec("a"), _spec("b", gpu_required=True)], machine=_machine(NO_GPU))
    assert r.ok and any("no NVIDIA GPU" in w for w in r.warnings)
    assert {e.engine_id: e.state for e in r.engines} == {"a": S.ELIGIBLE, "b": S.UNSUPPORTED_HARDWARE}


def test_old_python_is_a_required_failure_and_low_disk_a_warning():
    machine = _machine(python="3.8.10")
    machine["disk"]["workspace"]["free_gb"] = 3.0
    r = pf.run_preflight([], machine=machine)
    assert not r.ok and "3.8.10" in r.problems[0] and any("3.0 GB free" in w for w in r.warnings)


def test_real_registry_noncommercial_engines_are_refused_and_every_eligible_engine_carries_evidence():
    r = pf.run_preflight(machine=_machine(NO_GPU))
    by_id = {e.engine_id: e for e in r.engines}
    assert by_id["dust3r"].state is S.LICENSE_INELIGIBLE and by_id["mast3r"].state is S.LICENSE_INELIGIBLE
    assert all(e.evidence for e in r.engines if e.state is S.ELIGIBLE)  # AVAILABLE always carries what was verified
    assert sum(r.to_dict()["summary"].values()) == len(r.engines) > 0


def test_every_registered_engine_states_its_licence_and_commercial_status():
    from engine.multiengine.registry import default_registry

    unstated = [s.engine_id for s in default_registry(include_extended=True).all() if not s.licence or s.commercial_ok is None]
    assert unstated == []


def test_machine_facts_are_collected_without_importing_models():
    facts = pf.machine_facts(gpu=NO_GPU, cache_dirs={"here": pf.Path.cwd()})
    assert facts["python"]["version"] and facts["os"]["system"] and facts["gpu"]["status"] == "none"
    assert facts["disk"]["here"]["free_gb"] > 0 and "numpy" in facts["packages"]


def test_cli_json_output_is_valid_and_exit_code_follows_required_checks(capsys, monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("preflight_cli", Path(__file__).resolve().parent.parent / "scripts" / "preflight.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "run_preflight", lambda **kw: pf.run_preflight([_spec("x")], machine=_machine(NO_GPU)))
    assert cli.main(["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["engines"][0]["state"] == "eligible"
    monkeypatch.setattr(cli, "run_preflight", lambda **kw: pf.run_preflight([], machine=_machine(python="3.7.0")))
    assert cli.main([]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_duck_typed_specs_without_hardware_work_too():
    spec = SimpleNamespace(engine_id="ns", licence="MIT", commercial_ok=True, hardware=None, dependencies=(),
                           probe=lambda: Availability(AvailabilityStatus.AVAILABLE, "ok", evidence=("x",)))
    assert pf.judge_engine(spec, _machine()).state is S.ELIGIBLE


# ------------------------------------------------------------------------------------- weight licences and presence


def _loc(tmp_path):
    return pf.WeightLocations(tmp_path / "root", tmp_path / "hf", tmp_path / "torch")


def _put_hf(tmp_path, repo, files=("model.safetensors",)):
    snap = tmp_path / "hf" / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    for f in files:
        (snap / f).write_bytes(b"x")


def _opt(repo, licence, ok, kind="hf"):
    return WeightOption(repo, kind, repo, licence, ok, "https://example.test/card", "2026-12-16")


NC = _opt("org/model-original", "CC-BY-NC-4.0", False)
COMMERCIAL = _opt("org/model-commercial", "Apache-2.0", True)


def _judge(tmp_path, options, *, spec=None, machine=None, commercial=True):
    return pf.judge_engine(spec or _spec(), machine or _machine(NO_GPU), commercial=commercial,
                           manifest={"eng": options}, locations=_loc(tmp_path))


def test_noncommercial_weights_on_disk_are_a_mismatch_even_when_the_code_licence_is_permissive(tmp_path):
    _put_hf(tmp_path, NC.locator)  # Apache-2.0 engine code, CC-BY-NC checkpoint actually downloaded
    e = _judge(tmp_path, (NC, COMMERCIAL))
    assert e.state is S.LICENSE_INELIGIBLE and "weight-licence mismatch" in e.reason and "CC-BY-NC-4.0" in e.reason
    assert {w.locator: w.present for w in e.weights} == {NC.locator: True, COMMERCIAL.locator: False}


def test_the_commercial_checkpoint_makes_the_same_engine_eligible(tmp_path):
    _put_hf(tmp_path, NC.locator)
    _put_hf(tmp_path, COMMERCIAL.locator)
    assert _judge(tmp_path, (NC, COMMERCIAL)).state is S.ELIGIBLE


def test_every_checkpoint_noncommercial_is_license_ineligible_even_when_absent(tmp_path):
    e = _judge(tmp_path, (NC,))
    assert e.state is S.LICENSE_INELIGIBLE and "non-commercial" in e.reason


def test_unestablished_weight_licence_is_unverified_whether_or_not_present(tmp_path):
    unknown = _opt("org/unknown", None, None)
    assert _judge(tmp_path, (unknown,)).state is S.LICENSE_UNVERIFIED
    _put_hf(tmp_path, unknown.locator)
    e = _judge(tmp_path, (unknown,))
    assert e.state is S.LICENSE_UNVERIFIED and "never established" in e.reason


def test_engine_missing_from_the_manifest_is_unverified_for_commercial_but_not_for_research(tmp_path):
    kw = {"manifest": {}, "locations": _loc(tmp_path)}
    e = pf.judge_engine(_spec(), _machine(NO_GPU), **kw)
    assert e.state is S.LICENSE_UNVERIFIED and "never recorded" in e.reason
    assert pf.judge_engine(_spec(), _machine(NO_GPU), commercial=False, **kw).state is S.ELIGIBLE


def test_missing_weights_are_not_installed_even_though_the_probe_says_available(tmp_path):
    e = _judge(tmp_path, (COMMERCIAL,))  # probe=_ok -> "AVAILABLE": the package-import-only trap
    assert e.state is S.NOT_INSTALLED and e.missing == (COMMERCIAL.name,)
    assert "never downloads" in e.remediation and not (tmp_path / "hf").exists()


def test_a_config_file_alone_is_not_a_model(tmp_path):
    _put_hf(tmp_path, COMMERCIAL.locator, files=("config.json",))
    assert _judge(tmp_path, (COMMERCIAL,)).state is S.NOT_INSTALLED


def test_file_weights_are_found_in_the_torch_hub_cache_by_name(tmp_path):
    opt = _opt("sub/ckpt.pth", "MIT", True, kind="file")
    assert _judge(tmp_path, (opt,)).state is S.NOT_INSTALLED
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "ckpt.pth").write_bytes(b"x")
    assert _judge(tmp_path, (opt,)).state is S.ELIGIBLE


def test_research_mode_ignores_weight_licence_but_still_needs_the_weights(tmp_path):
    assert _judge(tmp_path, (NC,), commercial=False).state is S.NOT_INSTALLED
    _put_hf(tmp_path, NC.locator)
    assert _judge(tmp_path, (NC,), commercial=False).state is S.ELIGIBLE


def test_unreadable_weight_directory_is_probe_failed_not_missing(tmp_path, monkeypatch):
    def boom(self, *a, **k):
        raise PermissionError("denied")

    monkeypatch.setattr(pf.Path, "is_dir", boom)
    e = _judge(tmp_path, (COMMERCIAL,))
    assert e.state is S.PROBE_FAILED and "could not inspect weights" in e.reason


def test_a_failing_availability_probe_is_still_probe_failed_with_good_weights(tmp_path):
    _put_hf(tmp_path, COMMERCIAL.locator)

    def crash():
        raise RuntimeError("cuda init failed")

    e = _judge(tmp_path, (COMMERCIAL,), spec=_spec(probe=crash))
    assert e.state is S.PROBE_FAILED and "cuda init failed" in e.reason


def test_no_gpu_fallback_with_weights_present(tmp_path):
    _put_hf(tmp_path, COMMERCIAL.locator)
    assert _judge(tmp_path, (COMMERCIAL,), machine=_machine(NO_GPU)).state is S.ELIGIBLE  # CPU engine still runs
    gpu_only = _judge(tmp_path, (COMMERCIAL,), spec=_spec(gpu_required=True), machine=_machine(NO_GPU))
    assert gpu_only.state is S.UNSUPPORTED_HARDWARE  # weights on disk do not conjure a GPU


def test_report_json_carries_the_weight_statuses(tmp_path):
    _put_hf(tmp_path, COMMERCIAL.locator)
    rep = pf.run_preflight([_spec()], machine=_machine(NO_GPU), manifest={"eng": (NC, COMMERCIAL)}, locations=_loc(tmp_path))
    w = {x["locator"]: x for x in rep.to_dict()["engines"][0]["weights"]}
    assert w[COMMERCIAL.locator]["present"] is True and w[NC.locator]["commercial_ok"] is False


def test_shipped_manifest_covers_every_registered_engine_and_every_claim_has_a_source():
    from engine.multiengine.registry import default_registry

    ids = {s.engine_id for s in default_registry(include_extended=True).all()}
    assert ids <= set(WEIGHT_MANIFEST), f"engines without recorded weights: {sorted(ids - set(WEIGHT_MANIFEST))}"
    for eid, opts in WEIGHT_MANIFEST.items():
        for o in opts:
            if o.commercial_ok is not None:
                assert o.licence and o.source and o.checked_on, f"{eid}/{o.name}: a licence claim needs licence, source, date"
    vggt = {o.locator: o for o in WEIGHT_MANIFEST["vggt"]}
    assert vggt["facebook/VGGT-1B"].commercial_ok is False and vggt["facebook/VGGT-1B-Commercial"].commercial_ok is True
