"""Machine preflight: what THIS machine can honestly run, and why each engine is or is not eligible.

Reports OS, Python, package presence, NVIDIA GPU / VRAM, free disk and the engines' eligibility. It never imports a model
package, loads a weight or downloads anything: package presence comes from ``importlib.util.find_spec`` /
``importlib.metadata`` and GPU facts from ``nvidia-smi``. An engine is ``eligible`` only when its own registry probe returned
AVAILABLE with evidence -- a package that merely imports is not enough.

Every engine lands in exactly one state (``EligibilityState``):

* ``eligible``             probe verified dependency + checkpoint (+ binary); licence and hardware fit.
* ``not_installed``        a dependency, checkpoint or binary is missing (the probe said BLOCKED), or the installed torch is a
                           CPU build while the engine needs CUDA.
* ``license_ineligible``   the licence forbids commercial use (e.g. CC-BY-NC) -- not usable in a 1.0 release.
* ``license_unverified``   licence or commercial status was never established; treated as ineligible until it is.
* ``unsupported_hardware`` needs a GPU this machine does not have, or more VRAM than it has free.
* ``probe_failed``         the check itself crashed or returned nonsense; says nothing about the engine.

Order of judgement: software licence, then the licence AND presence of the weights it would load (``weight_licenses``: code
and checkpoints are licensed separately, and several probes say AVAILABLE on package import alone, so weights are checked
here on disk, independently of the probe), then hardware, then the availability probe. ``min_vram_mb`` is None for every
engine today (never measured); that is reported, not guessed. Nothing is downloaded: a missing checkpoint is reported with
where to get it.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from engine.hardware.weight_licenses import WEIGHT_MANIFEST, WeightOption

MIN_PYTHON = (3, 10)
MIN_FREE_DISK_GB = 20.0  # model caches + a reconstruction workspace; a floor for a warning, not a measured requirement
NVIDIA_SMI_FALLBACKS = (
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)
# Packages whose presence/version is reported (looked up, never imported).
PACKAGES = ("numpy", "torch", "torchvision", "transformers", "open3d", "opencv-python", "scipy", "fastapi", "sqlalchemy", "psutil")


class EligibilityState(str, Enum):
    ELIGIBLE = "eligible"
    NOT_INSTALLED = "not_installed"
    LICENSE_INELIGIBLE = "license_ineligible"
    LICENSE_UNVERIFIED = "license_unverified"
    UNSUPPORTED_HARDWARE = "unsupported_hardware"
    PROBE_FAILED = "probe_failed"


@dataclass(frozen=True)
class Gpu:
    status: str  # "present" | "none" | "probe_failed"
    name: str = ""
    total_mb: float | None = None
    free_mb: float | None = None
    driver: str = ""
    detail: str = ""


@dataclass(frozen=True)
class WeightStatus:
    """One checkpoint option an engine can load: its own licence (not the repo's) and whether it is on disk
    (``present`` None = the disk could not be inspected)."""

    name: str
    locator: str
    licence: str | None
    commercial_ok: bool | None
    present: bool | None
    source: str = ""
    checked_on: str = ""


@dataclass(frozen=True)
class WeightLocations:
    root: Path  # base for relative ``file`` weights (the repo / working directory)
    hf_cache: Path
    torch_hub: Path  # torch.hub checkpoint cache

    @classmethod
    def default(cls) -> WeightLocations:
        home = Path.home()
        hf = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", home / ".cache" / "huggingface")) / "hub")
        torch = Path(os.environ.get("TORCH_HOME", home / ".cache" / "torch")) / "hub" / "checkpoints"
        return cls(Path.cwd(), hf, torch)


@dataclass(frozen=True)
class EngineEligibility:
    engine_id: str
    state: EligibilityState
    reason: str
    remediation: str = ""
    licence: str = ""
    evidence: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    weights: tuple[WeightStatus, ...] = ()


@dataclass
class PreflightReport:
    machine: dict[str, Any]
    engines: list[EngineEligibility] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # required checks that failed (exit code 1)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "problems": self.problems,
            "warnings": self.warnings,
            "machine": self.machine,
            "engines": [{**asdict(e), "state": e.state.value} for e in self.engines],
            "summary": {s.value: sum(1 for e in self.engines if e.state is s) for s in EligibilityState},
        }


# ----------------------------------------------------------------------------------------------------- machine facts


def find_nvidia_smi(which: Callable[[str], str | None] = shutil.which, exists: Callable[[str], bool] = os.path.isfile) -> str | None:
    found = which("nvidia-smi")
    if found:
        return found
    return next((p for p in NVIDIA_SMI_FALLBACKS if exists(p)), None)


def probe_gpu(
    run: Callable[..., Any] = subprocess.run,
    find: Callable[[], str | None] = find_nvidia_smi,
) -> Gpu:
    """First NVIDIA GPU via nvidia-smi. No binary = "none" (no NVIDIA driver); a binary that fails or prints something we
    cannot parse = "probe_failed" (we do not know), never "none"."""
    exe = find()
    if exe is None:
        return Gpu("none", detail="nvidia-smi not found (no NVIDIA driver on PATH)")
    try:
        out = run([exe, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, timeout=15, shell=False)
    except Exception as exc:  # noqa: BLE001 -- a preflight reports, it never crashes
        return Gpu("probe_failed", detail=f"nvidia-smi could not run: {type(exc).__name__}: {exc}")
    if out.returncode != 0:
        return Gpu("probe_failed", detail=f"nvidia-smi exited {out.returncode}: {(out.stderr or out.stdout).strip()[:200]}")
    lines = [ln for ln in (out.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return Gpu("none", detail="nvidia-smi reports no devices")
    try:
        name, total, free, driver = [p.strip() for p in lines[0].split(",")]
        return Gpu("present", name, float(total), float(free), driver, detail=f"{len(lines)} device(s); using the first")
    except ValueError:
        return Gpu("probe_failed", detail=f"unparseable nvidia-smi output: {lines[0][:120]!r}")


def package_facts(names: Iterable[str] = PACKAGES) -> dict[str, dict[str, Any]]:
    """present/version for each package WITHOUT importing it. ``torch.cuda_build`` is read from the wheel's local version tag
    (``+cu121`` / ``+cpu``); None when the tag says nothing (then CUDA use is unknown, not assumed)."""
    out: dict[str, dict[str, Any]] = {}
    for n in names:
        mod = {"opencv-python": "cv2"}.get(n, n)
        try:
            present = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError):
            present = False
        version = ""
        if present:
            try:
                version = importlib.metadata.version(n)
            except importlib.metadata.PackageNotFoundError:
                version = ""
        out[n] = {"present": present, "version": version}
    torch = out.get("torch")
    if torch is not None:
        tv = torch["version"]
        torch["cuda_build"] = (True if "+cu" in tv else False if "+cpu" in tv else None) if tv else None
    return out


def _total_ram_mb() -> float | None:
    try:
        import psutil  # optional extra ("resources")

        return float(psutil.virtual_memory().total) / 2**20
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        try:
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong)] + [
                    (f"f{i}", ctypes.c_ulonglong) for i in range(5)]

            m = _Mem()
            m.length = ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):  # type: ignore[attr-defined,unused-ignore]
                return float(m.total) / 2**20
        except Exception:  # noqa: BLE001
            return None
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**20  # type: ignore[attr-defined,unused-ignore]
    except (ValueError, OSError, AttributeError):
        return None


def disk_facts(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for label, p in paths.items():
        probe = p
        while not probe.exists() and probe != probe.parent:  # nearest existing ancestor: the dir may not be created yet
            probe = probe.parent
        try:
            du = shutil.disk_usage(probe)
            out[label] = {"path": str(p), "free_gb": round(du.free / 2**30, 1), "total_gb": round(du.total / 2**30, 1)}
        except OSError as exc:
            out[label] = {"path": str(p), "error": f"{type(exc).__name__}: {exc}"}
    return out


def windows_long_paths_enabled() -> bool | None:
    """True/False on Windows (registry LongPathsEnabled); None elsewhere or when unreadable."""
    if os.name != "nt":
        return None
    try:
        import winreg  # type: ignore[import-not-found,unused-ignore]

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:  # type: ignore[attr-defined,unused-ignore]
            return bool(winreg.QueryValueEx(k, "LongPathsEnabled")[0])  # type: ignore[attr-defined,unused-ignore]
    except OSError:
        return None


def default_cache_dirs() -> dict[str, Path]:
    home = Path.home()
    return {
        "workspace": Path.cwd(),
        "torch_cache": Path(os.environ.get("TORCH_HOME", home / ".cache" / "torch")),
        "hf_cache": Path(os.environ.get("HF_HOME", home / ".cache" / "huggingface")),
    }


def machine_facts(gpu: Gpu | None = None, cache_dirs: Mapping[str, Path] | None = None) -> dict[str, Any]:
    gpu = gpu if gpu is not None else probe_gpu()
    v = sys.version_info
    return {
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version(),
               "machine": platform.machine(), "long_paths_enabled": windows_long_paths_enabled()},
        "python": {"version": f"{v.major}.{v.minor}.{v.micro}", "executable": sys.executable,
                   "virtualenv": sys.prefix != getattr(sys, "base_prefix", sys.prefix) or bool(os.environ.get("VIRTUAL_ENV"))},
        "ram_mb": _total_ram_mb(),
        "gpu": asdict(gpu),
        "packages": package_facts(),
        "disk": disk_facts(cache_dirs if cache_dirs is not None else default_cache_dirs()),
    }


# ----------------------------------------------------------------------------------------------------- eligibility


def _missing_dependencies(spec: Any) -> tuple[str, ...]:
    missing = []
    for dep in getattr(spec, "dependencies", ()) or ():
        name = str(dep).split("[")[0].split("=")[0].split(">")[0].split("<")[0].strip()
        mod = {"opencv-python": "cv2", "pillow": "PIL"}.get(name.lower(), name.replace("-", "_"))
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(name)
        except (ImportError, ValueError):
            missing.append(name)
    return tuple(missing)


_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


def weight_present(opt: WeightOption, loc: WeightLocations) -> bool | None:
    """True/False = the checkpoint is / is not on disk; None = the disk could not be inspected (permissions, I/O).
    Hugging Face weights count only when a weight FILE exists in a snapshot (a lone config.json is not a model)."""
    try:
        if opt.kind == "hf":
            snaps = loc.hf_cache / ("models--" + opt.locator.replace("/", "--")) / "snapshots"
            return snaps.is_dir() and any(p.suffix in _WEIGHT_SUFFIXES for p in snaps.rglob("*") if p.is_file() or p.is_symlink())
        return any(p.is_file() for p in (loc.root / opt.locator, loc.torch_hub / Path(opt.locator).name))
    except OSError:
        return None


def _judge_weights(
    eid: str, lic: str, opts: Sequence[WeightOption], loc: WeightLocations, commercial: bool,
) -> tuple[tuple[WeightStatus, ...], tuple[EligibilityState, str, str, tuple[str, ...]] | None]:
    """(statuses, blocker). ``blocker`` = (state, reason, remediation, missing) when the weights alone rule the engine out."""
    st = tuple(WeightStatus(o.name, o.locator, o.licence, o.commercial_ok, weight_present(o, loc), o.source, o.checked_on) for o in opts)
    unreadable = [s.name for s in st if s.present is None]
    if unreadable:
        return st, (EligibilityState.PROBE_FAILED, f"could not inspect weights on disk: {', '.join(unreadable)}",
                    "check permissions on the model cache directories", ())
    present = [s for s in st if s.present]
    if commercial:
        if any(s.commercial_ok is True for s in present):
            return st, None
        if present:  # something is on disk but none of it is cleared for commercial use
            bad = [s for s in present if s.commercial_ok is False]
            if bad:
                b = bad[0]
                return st, (EligibilityState.LICENSE_INELIGIBLE,
                            f"weight-licence mismatch: engine licence {lic or '(unstated)'}, but the checkpoint on disk "
                            f"{b.name} is {b.licence} (no commercial use)",
                            "remove it and use a commercially licensed checkpoint", ())
            return st, (EligibilityState.LICENSE_UNVERIFIED,
                        f"weights present ({', '.join(s.name for s in present)}) but their licence was never established",
                        "read the checkpoint licence and record it in engine/hardware/weight_licenses.py", ())
        cleared = [s for s in st if s.commercial_ok is True]
        if not cleared:  # nothing on disk, and no option is known to be commercially usable
            if any(s.commercial_ok is None for s in st):
                return st, (EligibilityState.LICENSE_UNVERIFIED,
                            "no checkpoint option has an established commercial licence (and none is on disk)",
                            "read the checkpoint licences and record them in engine/hardware/weight_licenses.py", ())
            return st, (EligibilityState.LICENSE_INELIGIBLE,
                        f"every known checkpoint is non-commercial ({', '.join(f'{s.name}: {s.licence}' for s in st)})",
                        "use a permissively licensed alternative, or obtain a commercial licence", ())
        need = cleared
    else:
        if present:
            return st, None
        need = list(st)
    return st, (EligibilityState.NOT_INSTALLED, f"weights not found on disk (any one needed): {', '.join(s.name for s in need)}",
                "download one yourself (preflight never downloads): " + "; ".join(f"{s.locator}" for s in need),
                tuple(s.name for s in need))


def judge_engine(
    spec: Any, machine: Mapping[str, Any], *, commercial: bool = True,
    manifest: Mapping[str, Sequence[WeightOption]] | None = None, locations: WeightLocations | None = None,
) -> EngineEligibility:
    """One engine's eligibility on ``machine`` (the dict from machine_facts). ``commercial`` = judge for a commercial 1.0.
    ``manifest`` maps engine_id -> checkpoint options (default: ``weight_licenses.WEIGHT_MANIFEST``)."""
    eid, lic = spec.engine_id, getattr(spec, "licence", "")
    statuses: tuple[WeightStatus, ...] = ()

    def result(state: EligibilityState, reason: str, remediation: str = "", **kw: Any) -> EngineEligibility:
        return EngineEligibility(eid, state, reason, remediation, lic, weights=statuses, **kw)

    # 1. licence -- a forbidden or unestablished licence outranks everything else
    if commercial:
        if getattr(spec, "commercial_ok", None) is False:
            return result(EligibilityState.LICENSE_INELIGIBLE, f"licence {lic or '(unstated)'} does not permit commercial use",
                          "use a permissively licensed alternative, or obtain a commercial licence")
        if not lic or getattr(spec, "commercial_ok", None) is None:
            return result(EligibilityState.LICENSE_UNVERIFIED, "licence or commercial-use status was never established",
                          "read the repository and weights licences and record them in the registry")
    # 2. the weights it would load: their own licence, and presence on disk (independent of the probe)
    opts = (WEIGHT_MANIFEST if manifest is None else manifest).get(eid)
    if opts is None:
        if commercial:
            return result(EligibilityState.LICENSE_UNVERIFIED, "the licence of this engine's weights was never recorded",
                          "add the engine's checkpoints and their licences to engine/hardware/weight_licenses.py")
    elif opts:
        statuses, blocker = _judge_weights(eid, lic, opts, locations or WeightLocations.default(), commercial)
        if blocker:
            state, reason, remediation, missing = blocker
            return result(state, reason, remediation, missing=missing)
    # 3. hardware
    gpu = machine.get("gpu", {})
    hw = getattr(spec, "hardware", None)
    if hw is not None and (hw.gpu_required or not hw.cpu_supported):
        if gpu.get("status") == "probe_failed":
            return result(EligibilityState.PROBE_FAILED, f"needs a GPU and the GPU probe failed: {gpu.get('detail', '')}",
                          "fix nvidia-smi / the NVIDIA driver, then re-run preflight")
        if gpu.get("status") != "present":
            return result(EligibilityState.UNSUPPORTED_HARDWARE, "needs an NVIDIA GPU; none detected",
                          "run on a machine with a CUDA GPU (no CPU fallback for this engine)")
        need, free = hw.min_vram_mb, gpu.get("free_mb")
        if need is not None and free is not None and free < need:
            return result(EligibilityState.UNSUPPORTED_HARDWARE,
                          f"needs {need:.0f} MB VRAM; {free:.0f} MB free of {gpu.get('total_mb') or 0:.0f} MB",
                          "close other GPU programs or use a smaller model")
        if machine.get("packages", {}).get("torch", {}).get("cuda_build") is False:
            return result(EligibilityState.NOT_INSTALLED, "installed torch is a CPU build but this engine needs CUDA",
                          "install the CUDA build of torch for this driver", missing=("torch (CUDA build)",))
    # 4. the engine's own probe -- necessary, never sufficient (weights were checked above)
    try:
        avail = spec.probe()
    except Exception as exc:  # noqa: BLE001
        return result(EligibilityState.PROBE_FAILED, f"availability probe raised {type(exc).__name__}: {exc}",
                      "fix the probe or the environment it checks")
    if not hasattr(avail, "ok") or not hasattr(avail, "reason"):
        return result(EligibilityState.PROBE_FAILED, "probe returned no Availability record")
    if avail.ok:
        return result(EligibilityState.ELIGIBLE, avail.reason, evidence=tuple(avail.evidence))
    return result(EligibilityState.NOT_INSTALLED, avail.reason, getattr(avail, "remediation", ""), missing=_missing_dependencies(spec))


def run_preflight(
    specs: Sequence[Any] | None = None,
    *,
    machine: Mapping[str, Any] | None = None,
    commercial: bool = True,
    min_free_gb: float = MIN_FREE_DISK_GB,
    manifest: Mapping[str, Sequence[WeightOption]] | None = None,
    locations: WeightLocations | None = None,
) -> PreflightReport:
    """Machine facts + every engine's eligibility. ``specs`` defaults to the full multi-engine registry."""
    if specs is None:
        from engine.multiengine.registry import default_registry

        specs = default_registry(include_extended=True).all()
    m = dict(machine) if machine is not None else machine_facts()
    report = PreflightReport(machine=m)
    v = tuple(int(x) for x in m["python"]["version"].split(".")[:2])
    if v < MIN_PYTHON:
        report.problems.append(f"Python {m['python']['version']} is older than {MIN_PYTHON[0]}.{MIN_PYTHON[1]}")
    gpu = m["gpu"]
    if gpu["status"] == "none":
        report.warnings.append("no NVIDIA GPU detected: GPU-only engines are unsupported; CPU engines still run")
    elif gpu["status"] == "probe_failed":
        report.warnings.append(f"GPU probe failed ({gpu['detail']}); GPU availability is unknown, not assumed absent")
    for label, d in m["disk"].items():
        if "error" in d:
            report.warnings.append(f"disk {label}: {d['error']}")
        elif d["free_gb"] < min_free_gb:
            report.warnings.append(f"disk {label}: {d['free_gb']} GB free at {d['path']} (< {min_free_gb:.0f} GB)")
    if m["os"].get("long_paths_enabled") is False:
        report.warnings.append("Windows long paths are disabled: deep model/cache paths can fail")
    loc = locations or WeightLocations.default()
    report.engines = [judge_engine(s, m, commercial=commercial, manifest=manifest, locations=loc) for s in specs]
    return report
