"""Memory-aware stage admission (Workstream 4).

Before a stage runs, ``StageAdmission.admit`` reads available system RAM and free VRAM and compares them with the stage's
declared estimate (``STAGE_NEEDS``; estimates, to be replaced by measured values from ``job_stage_runs`` -- see
``scripts/profile_stage_rss.py``). The outcome is always explicit and recorded on the stage result:

* ``admit``  -- enough memory; the stage runs.
* ``degrade`` -- not enough for the normal path but enough for the DECLARED fallback; the fallback and its quality effect are
  recorded as a stage warning (the stage becomes ``degraded`` -> job ``partial``), never a silent weaker result.
* ``defer`` -- not enough right now; wait (collecting garbage) up to ``max_wait_s`` for memory to free up.
* ``fail``  -- still not enough after the wait; the stage fails with the measured numbers in its error. A stage is never
  silently skipped.

Modes (``RE_MEMORY_ADMISSION``): ``enforce`` (default), ``record`` (measure and record only, never refuse), ``off``.
Reading memory never imports torch (which itself costs hundreds of MB): VRAM comes from an already-imported torch, else
``nvidia-smi``, else unknown.
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from engine.hardware.model_pool import MEASURED_VRAM_MB

MB = 1024 * 1024


@dataclass(frozen=True)
class StageNeed:
    ram_mb: float = 0.0
    vram_mb: float = 0.0
    #: optional declared fallback the STAGE honours (``ctx.state["admission"][stage]["fallback"]``); used when the normal path does not fit
    fallback: str | None = None
    fallback_ram_mb: float = 0.0
    fallback_vram_mb: float = 0.0
    quality_effect: str | None = None


#: ESTIMATES (MB) for the coarse and fine stages. ``reconstruct`` carries the multi-view rung and the ladder's fine stages
#: (the fine-stage rows only report), and a real run peaked at 3.69 GB RSS in total. GPU VRAM estimates are populated
#: by ``build_workload_needs`` from ``MEASURED_VRAM_MB`` when CUDA/GPU is active on the machine.
STAGE_NEEDS: dict[str, StageNeed] = {
    "evidence_resolve": StageNeed(ram_mb=150),
    "evidence_quality": StageNeed(ram_mb=400),
    "reconstruct": StageNeed(ram_mb=2500),
    "depth": StageNeed(ram_mb=900),
    "perception": StageNeed(ram_mb=1200),
    "dense": StageNeed(ram_mb=1600),
    "mesh": StageNeed(ram_mb=800),
    "detail": StageNeed(ram_mb=900),
    "spatial_global": StageNeed(ram_mb=1200),
    "compile_validate": StageNeed(ram_mb=600),
    "changeset_commit": StageNeed(ram_mb=200),
}


def build_workload_needs(
    *,
    photo_count: int | None = None,
    quality_profile: str | None = None,
    gpu_available: bool | None = None,
) -> tuple[dict[str, StageNeed], dict[str, str]]:
    """Derive defensible stage RAM/VRAM needs from workload size, quality profile, and measured model profiles.

    Uncertainty & precision rules:
    - VRAM estimates come from ``MEASURED_VRAM_MB`` (measured on 6 GB RTX 4050) only when GPU is available;
      fine stages run sequentially and unload between models, so the peak VRAM need is the largest single model
      (``grounding_dino_tiny_fp16`` = 1700 MB), never the sum across models.
    - When ``photo_count`` is unknown (``None``), unscaled base estimates are kept without inventing a count.
    - Quality profiles never silently downgrade: higher-precision profiles may increase estimated headroom
      margin, but never lower quality to fit.
    """
    if gpu_available is None:
        _, _, vram_src = read_vram_mb()
        gpu_available = vram_src in ("torch", "nvidia-smi")

    extra_ram = 0.0
    if photo_count is not None and photo_count > 10:
        # Conservative working-set margin (~45 MB/photo above 10 photos, capped at 2500 MB)
        extra_ram = min(2500.0, float(photo_count - 10) * 45.0)

    profile_mult = 1.15 if (quality_profile or "").strip().lower() in ("high", "high_precision", "fine") else 1.0

    peak_perception_vram = max(
        MEASURED_VRAM_MB.get("grounding_dino_tiny_fp16", 1700.0),
        MEASURED_VRAM_MB.get("sam2_1_hiera_small_fp32", 1670.0),
        MEASURED_VRAM_MB.get("mask_rcnn", 1550.0),
    )
    depth_vram = MEASURED_VRAM_MB.get("dpt_hybrid", 680.0)

    needs = dict(STAGE_NEEDS)
    basis: dict[str, str] = {}

    recon_ram = round((2500.0 + extra_ram) * profile_mult, 1)
    recon_vram = peak_perception_vram if gpu_available else 0.0
    needs["reconstruct"] = StageNeed(ram_mb=recon_ram, vram_mb=recon_vram)
    basis["reconstruct"] = (
        "base 2500 MB RAM"
        + (f" + {extra_ram:.0f} MB workload margin (N={photo_count})" if extra_ram > 0 else "")
        + (f" x{profile_mult:.2f} ({quality_profile})" if profile_mult != 1.0 else "")
        + (
            f"; VRAM {recon_vram:.0f} MB from MEASURED_VRAM_MB sequential peak (whole-device estimate)"
            if gpu_available
            else "; GPU unavailable (CPU path, VRAM not gated)"
        )
    )

    if gpu_available:
        needs["depth"] = StageNeed(ram_mb=900.0, vram_mb=depth_vram)
        basis["depth"] = f"VRAM {depth_vram:.0f} MB from MEASURED_VRAM_MB['dpt_hybrid'] (whole-device estimate)"
        needs["perception"] = StageNeed(ram_mb=1200.0, vram_mb=peak_perception_vram)
        basis["perception"] = (
            f"VRAM {peak_perception_vram:.0f} MB from MEASURED_VRAM_MB['grounding_dino_tiny_fp16'] (whole-device estimate)"
        )
        needs["dense"] = StageNeed(ram_mb=round((1600.0 + extra_ram * 0.5) * profile_mult, 1), vram_mb=1024.0)
        basis["dense"] = "1024 MB VRAM floor for GPU dense MVS (whole-device estimate)"
    else:
        basis["depth"] = "CPU path (VRAM not gated)"
        basis["perception"] = "CPU path (VRAM not gated)"
        needs["dense"] = StageNeed(ram_mb=round((1600.0 + extra_ram * 0.5) * profile_mult, 1), vram_mb=0.0)
        basis["dense"] = "CPU dense/plane-sweep path (VRAM not gated)"

    return needs, basis


@dataclass
class MemorySnapshot:
    avail_ram_mb: float | None
    rss_mb: float | None
    free_vram_mb: float | None
    vram_source: str = "unknown"


@dataclass
class Admission:
    stage: str
    decision: str  # admit | degrade | fail   (``defer`` is internal: it resolves to one of these)
    reason: str
    fallback: str | None = None
    quality_effect: str | None = None
    waited_s: float = 0.0
    snapshot: MemorySnapshot | None = None
    metrics: dict[str, float] = field(default_factory=dict)


# ---- readers (never raise; None = unknown) ----------------------------------------------------------------------------

def _win_counters():
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    class MEMSTATUS(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

    return ctypes, PMC, MEMSTATUS


def read_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore

        return psutil.Process().memory_info().rss / MB
    except Exception:  # noqa: BLE001 -- psutil missing or failing: fall through to the platform readers
        pass
    try:
        if sys.platform == "win32":
            ctypes, PMC, _ = _win_counters()
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / MB
            return None
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / MB
    except Exception:  # noqa: BLE001
        return None


def read_available_ram_mb() -> float | None:
    try:
        import psutil  # type: ignore

        return psutil.virtual_memory().available / MB
    except Exception:  # noqa: BLE001
        pass
    try:
        if sys.platform == "win32":
            ctypes, _, MEMSTATUS = _win_counters()
            st = MEMSTATUS()
            st.dwLength = ctypes.sizeof(MEMSTATUS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullAvailPhys / MB
            return None
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except Exception:  # noqa: BLE001
        pass
    return None


def read_total_ram_mb() -> float | None:
    try:
        import psutil  # type: ignore

        return psutil.virtual_memory().total / MB
    except Exception:  # noqa: BLE001
        pass
    try:
        if sys.platform == "win32":
            ctypes, _, MEMSTATUS = _win_counters()
            st = MEMSTATUS()
            st.dwLength = ctypes.sizeof(MEMSTATUS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullTotalPhys / MB
            return None
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024
    except Exception:  # noqa: BLE001
        pass
    return None


def read_vram_mb() -> tuple[float | None, float | None, str]:
    """(free MB, total MB, source). Never imports torch; an already-imported CUDA torch wins, else nvidia-smi, else unknown.
    Note: both sources report whole-device VRAM shared across processes, not per-process usage."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return free_b / MB, total_b / MB, "torch"
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3, check=True).stdout.strip().splitlines()
        parts = [p.strip() for p in out[0].split(",")]
        return float(parts[0]), float(parts[1]), "nvidia-smi"
    except Exception:  # noqa: BLE001 -- no NVIDIA driver / tool: unknown, not zero
        return None, None, "unknown"


def read_free_vram_mb() -> tuple[float | None, str]:
    """(free MB, source). Never imports torch; an already-imported CUDA torch wins, else nvidia-smi, else unknown."""
    free_mb, _, source = read_vram_mb()
    return free_mb, source


def read_resource_snapshot() -> dict:
    """Live machine RAM and VRAM readings for status endpoints; never invents missing values."""
    avail_ram = read_available_ram_mb()
    total_ram = read_total_ram_mb()
    rss = read_rss_mb()
    free_vram, total_vram, vram_source = read_vram_mb()
    return {
        "ram": {
            "available_mb": round(avail_ram, 1) if avail_ram is not None else None,
            "total_mb": round(total_ram, 1) if total_ram is not None else None,
            "process_rss_mb": round(rss, 1) if rss is not None else None,
        },
        "vram": {
            "free_mb": round(free_vram, 1) if free_vram is not None else None,
            "total_mb": round(total_vram, 1) if total_vram is not None else None,
            "source": vram_source,
            "scope": "whole_device" if vram_source in ("torch", "nvidia-smi") else "unavailable",
        },
    }


def snapshot(want_vram: bool = True) -> MemorySnapshot:
    """``want_vram=False`` skips the VRAM probe (``nvidia-smi`` spawns a process): only stages that declare a VRAM need pay for it."""
    free_vram, src = read_free_vram_mb() if want_vram else (None, "not probed")
    return MemorySnapshot(read_available_ram_mb(), read_rss_mb(), free_vram, src)


def release_resources() -> None:
    """After a stage: collect garbage and return cached CUDA blocks (only if torch is already loaded -- never import it here)."""
    gc.collect()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 -- releasing is best effort; it must never fail a stage
        pass


class RssSampler:
    """Samples process RSS while a stage runs, so the recorded peak is the stage's, not the process lifetime's."""

    def __init__(self, interval_s: float = 0.1, reader: Callable[[], float | None] = read_rss_mb) -> None:
        self._interval, self._reader = interval_s, reader
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        v = self._reader()
        if v is not None and (self.peak_mb is None or v > self.peak_mb):
            self.peak_mb = v

    def __enter__(self) -> RssSampler:
        self._sample()

        def loop() -> None:
            while not self._stop.wait(self._interval):
                self._sample()

        self._thread = threading.Thread(target=loop, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()


# ---- policy -----------------------------------------------------------------------------------------------------------

def _shortfall(need_ram: float, need_vram: float, snap: MemorySnapshot, reserve_mb: float) -> list[str]:
    out = []
    if need_ram > 0 and snap.avail_ram_mb is not None and snap.avail_ram_mb - reserve_mb < need_ram:
        out.append(f"RAM: need {need_ram:.0f} MB + {reserve_mb:.0f} MB reserve, {snap.avail_ram_mb:.0f} MB available")
    if need_vram > 0:
        if snap.free_vram_mb is None:
            out.append(f"VRAM: need {need_vram:.0f} MB but no GPU memory reading is available ({snap.vram_source})")
        elif snap.free_vram_mb < need_vram:
            out.append(f"VRAM: need {need_vram:.0f} MB, {snap.free_vram_mb:.0f} MB free")
    return out


class StageAdmission:
    def __init__(self, *, mode: str = "enforce", needs: dict[str, StageNeed] | None = None, reserve_mb: float = 768.0,
                 max_wait_s: float = 30.0, poll_s: float = 2.0, reader: Callable[[], MemorySnapshot] | None = None,
                 sleep: Callable[[float], None] = time.sleep, release: Callable[[], None] = release_resources,
                 sampler_interval_s: float = 0.1, preserve_quality: bool = False,
                 basis_by_stage: dict[str, str] | None = None) -> None:
        self.mode, self.needs, self.reserve_mb = mode, STAGE_NEEDS if needs is None else needs, reserve_mb
        self.max_wait_s, self.poll_s, self._reader, self._sleep, self.release = max_wait_s, poll_s, reader, sleep, release
        self.sampler_interval_s = sampler_interval_s
        self.preserve_quality = preserve_quality
        self.basis_by_stage = basis_by_stage or {}

    @classmethod
    def from_env(cls, **kw) -> StageAdmission | None:
        mode = (os.environ.get("RE_MEMORY_ADMISSION") or "enforce").strip().lower()
        if mode == "off":
            return None
        if mode not in ("enforce", "record"):
            mode = "enforce"

        def num(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, default))
            except ValueError:
                return default

        preserve_quality = kw.pop("preserve_quality", os.environ.get("RE_ADMISSION_ALLOW_DOWNGRADE") != "1")
        reserve_mb = kw.pop("reserve_mb", num("RE_MEMORY_RESERVE_MB", 768.0))
        max_wait_s = kw.pop("max_wait_s", num("RE_ADMISSION_MAX_WAIT_S", 30.0))
        return cls(
            mode=mode,
            reserve_mb=reserve_mb,
            max_wait_s=max_wait_s,
            preserve_quality=preserve_quality,
            **kw,
        )

    def after_stage(self, stage: str, rss_before: float | None, rss_after: float | None, failed: bool) -> bool:
        """Release resources after a stage. A full ``gc.collect`` holds the GIL (it stalls the API's event loop for hundreds of ms on
        a large heap), so it runs only when it can matter: a failed stage, a heavy stage (declared need >= 500 MB RAM or any VRAM) or
        measured RSS growth over 150 MB. Returns whether it released."""
        need = self.needs.get(stage, StageNeed())
        grew = rss_before is not None and rss_after is not None and rss_after - rss_before > 150
        if failed or grew or need.ram_mb >= 500 or need.vram_mb > 0:
            self.release()
            return True
        return False

    def admit(
        self,
        stage: str,
        *,
        on_defer: Callable[[str, list[str], float, MemorySnapshot], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> Admission:
        need = self.needs.get(stage, StageNeed())
        self._read = self._reader or (lambda: snapshot(want_vram=need.vram_mb > 0 or need.fallback_vram_mb > 0))
        snap = self._read()
        waited = 0.0
        problems = _shortfall(need.ram_mb, need.vram_mb, snap, self.reserve_mb)
        metrics: dict[str, float] = {"admission_need_ram_mb": need.ram_mb, "admission_need_vram_mb": need.vram_mb}
        if self.mode == "record" or not problems:
            adm = Admission(stage, "admit", "within budget" if not problems else f"record mode, would refuse: {'; '.join(problems)}")
        else:
            adm = None
            while adm is None:
                if (
                    not self.preserve_quality
                    and need.fallback
                    and not _shortfall(need.fallback_ram_mb, need.fallback_vram_mb, snap, self.reserve_mb)
                ):
                    adm = Admission(stage, "degrade", f"normal path does not fit ({'; '.join(problems)}); using fallback {need.fallback!r}",
                                    need.fallback, need.quality_effect or "reduced quality; see fallback")
                    break
                if should_cancel is not None and should_cancel():
                    adm = Admission(stage, "cancelled", f"cancelled while deferred for memory: {'; '.join(problems)}")
                    break
                if waited >= self.max_wait_s:
                    adm = Admission(stage, "fail", f"insufficient memory after waiting {waited:.0f}s: {'; '.join(problems)}")
                    break
                if on_defer is not None:
                    on_defer(stage, problems, waited, snap)
                self.release()                       # a stage that just ended may still hold memory
                self._sleep(self.poll_s)
                waited += self.poll_s
                snap = self._read()
                problems = _shortfall(need.ram_mb, need.vram_mb, snap, self.reserve_mb)
                if not problems:
                    adm = Admission(stage, "admit", f"admitted after waiting {waited:.0f}s for memory")
        adm.waited_s, adm.snapshot = waited, snap
        for k, v in (("avail_ram_before_mb", snap.avail_ram_mb), ("rss_before_mb", snap.rss_mb), ("free_vram_before_mb", snap.free_vram_mb)):
            if v is not None:
                metrics[k] = round(v, 1)
        metrics["admission_waited_s"] = waited
        if waited > 0 and adm.decision == "admit":
            metrics["admission_deferred_admitted"] = 1.0
        adm.metrics = metrics
        return adm
