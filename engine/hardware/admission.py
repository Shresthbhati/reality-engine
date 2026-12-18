"""Memory-aware stage admission (Workstream 4).

Before a stage runs, ``StageAdmission.admit`` reads available system RAM and free VRAM and compares them with the stage's
declared estimate (``STAGE_NEEDS``; estimates, to be replaced by measured values from ``job_stage_runs`` -- see
``scripts/profile_stage_rss.py``). Both readings are machine-wide and both comparisons keep headroom for everything else
running on it (``RE_MEMORY_RESERVE_MB``, ``RE_VRAM_RESERVE_MB``): Reality Engine never assumes it owns the host. The
outcome is always explicit and recorded on the stage result:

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
from engine.hardware.reservations import Reservation, ReservationBook, global_reservation_book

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


#: ESTIMATES (MB) for the coarse in-process stages. ``reconstruct`` carries the multi-view rung and the ladder's fine stages
#: (the fine-stage rows only report), and a real run peaked at 3.69 GB RSS in total. Replace with measured numbers.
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

#: GPU memory the COLMAP patch-match dense stage was measured to use on the RTX 4050
#: ("at most about 0.4 GiB of GPU memory", docs/audits/RTX4050_APPLICATION_COMPATIBILITY.md).
DENSE_MVS_MEASURED_VRAM_MB = 391.0


def fine_stage_needs() -> dict[str, StageNeed]:
    """VRAM needs of the fine stages that run INSIDE the ``reconstruct`` rung.

    ``engine.pipeline.stages.ladder.run_fine_stages`` executes depth, perception,
    dense, ... in-process, so that is where they are admitted; the top-level
    stages of the same names only REPORT the rung's results and do no work.

    Every value is derived from an existing measurement, never estimated here:

    * ``depth`` -- the larger depth backend's weights: ``MEASURED_VRAM_MB``
      (``dpt_hybrid`` 680 MB, the default; ``depth_anything_v2_small_fp16`` 420 MB).
    * ``perception`` -- the default grounded detector AND the SAM 2 mask source
      are resident during the same pass, so their measured footprints add up:
      ``grounding_dino_tiny_fp16`` 1700 MB + ``sam2_1_hiera_small_fp32`` 1670 MB.
      The COCO Mask R-CNN path (``mask_rcnn`` 1550 MB) is smaller.
    * ``dense`` -- no torch model; the measured COLMAP dense MVS figure above.

    Only models with a measured entry are counted; activations and not-yet
    measured models (e.g. the opt-in attribute pass) are not, so these are a
    measured FLOOR for the stage, not a claim about its true peak.
    """
    from engine.hardware.model_pool import MEASURED_VRAM_MB

    return {
        "depth": StageNeed(vram_mb=max(MEASURED_VRAM_MB["dpt_hybrid"], MEASURED_VRAM_MB["depth_anything_v2_small_fp16"])),
        "perception": StageNeed(
            vram_mb=MEASURED_VRAM_MB["grounding_dino_tiny_fp16"] + MEASURED_VRAM_MB["sam2_1_hiera_small_fp32"]
        ),
        "dense": StageNeed(vram_mb=DENSE_MVS_MEASURED_VRAM_MB),
    }




def build_workload_needs(
    *,
    photo_count: int | None = None,
    quality_profile: str | None = None,
    gpu_available: bool | None = None,
) -> tuple[dict[str, StageNeed], dict[str, str]]:
    """Derive defensible stage RAM/VRAM needs from workload size, quality profile, and measured model profiles."""
    if gpu_available is None:
        _, _, vram_src = read_vram_mb()
        gpu_available = vram_src in ("torch", "nvidia-smi")

    extra_ram = 0.0
    if photo_count is not None and photo_count > 10:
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
    decision: str  # admit | degrade | cancelled | fail (``defer`` is internal: it resolves to one of these)
    reason: str
    fallback: str | None = None
    quality_effect: str | None = None
    waited_s: float = 0.0
    snapshot: MemorySnapshot | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    #: The atomic claim on memory this admission granted, if any. The caller MUST
    #: release it when the stage ends -- on every path (success, refusal,
    #: exception, timeout, cancellation).
    reservation: Reservation | None = None

    def release(self) -> bool:
        """Release the reservation (idempotent). True only for the call that released it."""
        return self.reservation.release() if self.reservation is not None else False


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
        import psutil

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
        import psutil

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
        import psutil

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
    """(free MB, total MB, source). Never imports torch; an already-imported CUDA torch wins, else nvidia-smi, else unknown."""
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


def _visible_gpu_indices() -> list[int] | None:
    """CUDA_VISIBLE_DEVICES as physical indices, or None when unset/opaque (UUIDs, MIG).

    The device the process will actually use is the FIRST visible one; reading GPU 0
    blindly would report another card's free memory when the order is remapped.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts or any(not p.isdigit() for p in parts):
        return None
    return [int(p) for p in parts]


def _select_free_vram(rows: dict[int, float], visible: list[int] | None) -> float | None:
    """Free MB of the GPU this process would use: the first visible one, else GPU 0 (min index)."""
    if not rows:
        return None
    if visible:
        for idx in visible:
            if idx in rows:
                return rows[idx]
    return rows[min(rows)]


def _torch_free_vram_mb(torch) -> float | None:
    try:
        if torch is not None and torch.cuda.is_available():
            return torch.cuda.mem_get_info()[0] / MB
    except Exception:  # noqa: BLE001
        pass
    return None


def _nvidia_smi_free_vram_mb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3, check=True).stdout.strip().splitlines()
        rows: dict[int, float] = {}
        for line in out:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                try:
                    rows[int(parts[0])] = float(parts[1])
                except ValueError:
                    continue
        return _select_free_vram(rows, _visible_gpu_indices())
    except Exception:  # noqa: BLE001 -- no NVIDIA driver / tool: unknown, not zero
        return None


def read_free_vram_mb() -> tuple[float | None, str]:
    """(free MB, source). Never imports torch.

    Free memory is the DEVICE's free memory, so other processes' allocations are already
    excluded -- and with several GPUs the reading follows CUDA_VISIBLE_DEVICES instead of
    always reporting card 0.

    Under Windows WDDM, ``torch.cuda.mem_get_info`` was measured to report the same free
    VRAM whether another process held 0 or 5.5 GiB (RTX 4050 audit), so there nvidia-smi --
    which sees the other process -- is preferred. Elsewhere an already-imported CUDA torch
    is the cheapest accurate source.
    """
    torch = sys.modules.get("torch")
    prefer_torch = sys.platform != "win32"
    if prefer_torch:
        free = _torch_free_vram_mb(torch)
        if free is not None:
            return free, "torch"
    free = _nvidia_smi_free_vram_mb()
    if free is not None:
        return free, "nvidia-smi"
    if not prefer_torch:
        free = _torch_free_vram_mb(torch)
        if free is not None:
            return free, "torch"
    return None, "unknown"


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

def _shortfall(need_ram: float, need_vram: float, snap: MemorySnapshot, reserve_mb: float,
               vram_reserve_mb: float = 0.0) -> list[str]:
    """The reasons the stage does not fit, with the measured numbers.

    Both reserves exist because this process shares the machine: `reserve_mb` keeps
    the OS/other processes alive, `vram_reserve_mb` leaves room for the display and
    other GPU clients that may grow while the stage runs.
    """
    out = []
    if need_ram > 0 and snap.avail_ram_mb is not None and snap.avail_ram_mb - reserve_mb < need_ram:
        out.append(f"RAM: need {need_ram:.0f} MB + {reserve_mb:.0f} MB reserve, {snap.avail_ram_mb:.0f} MB available")
    if need_vram > 0:
        if snap.free_vram_mb is None:
            out.append(f"VRAM: need {need_vram:.0f} MB but no GPU memory reading is available ({snap.vram_source})")
        elif snap.free_vram_mb - vram_reserve_mb < need_vram:
            out.append(f"VRAM: need {need_vram:.0f} MB + {vram_reserve_mb:.0f} MB reserve, {snap.free_vram_mb:.0f} MB free")
    return out


class StageAdmission:
    def __init__(self, *, mode: str = "enforce", needs: dict[str, StageNeed] | None = None, reserve_mb: float = 768.0,
                 vram_reserve_mb: float = 512.0,
                 max_wait_s: float = 30.0, poll_s: float = 2.0, reader: Callable[[], MemorySnapshot] | None = None,
                 sleep: Callable[[float], None] = time.sleep, release: Callable[[], None] = release_resources,
                 sampler_interval_s: float = 0.1, book: ReservationBook | None = None,
                 preserve_quality: bool = False, basis_by_stage: dict[str, str] | None = None) -> None:
        self.mode, self.needs, self.reserve_mb = mode, STAGE_NEEDS if needs is None else needs, reserve_mb
        self.vram_reserve_mb = vram_reserve_mb
        self.max_wait_s, self.poll_s, self._reader, self._sleep, self.release = max_wait_s, poll_s, reader, sleep, release
        self.sampler_interval_s = sampler_interval_s
        # One ledger per process by default, so every job's admission spends from the same pool.
        self.book = book if book is not None else global_reservation_book()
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
        vram_reserve_mb = kw.pop("vram_reserve_mb", num("RE_VRAM_RESERVE_MB", 512.0))
        max_wait_s = kw.pop("max_wait_s", num("RE_ADMISSION_MAX_WAIT_S", 30.0))
        return cls(mode=mode, reserve_mb=reserve_mb, vram_reserve_mb=vram_reserve_mb,
                   max_wait_s=max_wait_s, preserve_quality=preserve_quality, **kw)

    def for_needs(self, needs: dict[str, StageNeed]) -> StageAdmission:
        """A second policy over another need map (e.g. the rung's fine stages), sharing this
        one's mode, reserves and limits -- so every admission in a job obeys one policy."""
        return StageAdmission(
            mode=self.mode, needs=needs, reserve_mb=self.reserve_mb, vram_reserve_mb=self.vram_reserve_mb,
            max_wait_s=self.max_wait_s, poll_s=self.poll_s, reader=self._reader, sleep=self._sleep,
            release=self.release, sampler_interval_s=self.sampler_interval_s, book=self.book,
            preserve_quality=self.preserve_quality, basis_by_stage=self.basis_by_stage,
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

    def _headroom_after_reserve(self, snap: MemorySnapshot, reservation: Reservation) -> bool:
        """Re-check live availability with the claim held: did memory shrink between the reading and
        the reservation (another process grew)? The claim counts against the snapshot, so the
        reserves must still be intact."""
        if reservation.ram_mb > 0 and snap.avail_ram_mb is not None:
            if snap.avail_ram_mb - self.book.reserved_ram_mb - self.reserve_mb < 0:
                return False
        if reservation.vram_mb > 0:
            if snap.free_vram_mb is None:
                return False
            if snap.free_vram_mb - self.book.reserved_vram_mb - self.vram_reserve_mb < 0:
                return False
        return True

    def admit(self, stage: str, should_cancel: Callable[[], bool] | None = None,
              owner: str | None = None,
              on_defer: Callable[[str, list[str], float, MemorySnapshot], None] | None = None) -> Admission:
        """Decide whether ``stage`` may run, and atomically claim its memory if so.

        The claim is taken from the process-wide book, so simultaneous admissions
        cannot all pass on the same reported free memory. Waiting is bounded by
        ``max_wait_s``, re-reads live availability every poll, and stops as soon as
        ``should_cancel`` reports true (decision ``cancelled``, no claim). A claim
        is re-checked against a fresh reading before it is kept: if availability
        shrank in between, it is released and the wait continues -- a stale good
        reading never turns into a false admit.

        The caller owns the returned ``Admission.reservation`` and must release it
        when the stage ends, on every path.
        """
        need = self.needs.get(stage, StageNeed())
        self._read = self._reader or (lambda: snapshot(want_vram=need.vram_mb > 0 or need.fallback_vram_mb > 0))
        owner = owner or stage
        snap = self._read()
        waited = 0.0
        problems = _shortfall(need.ram_mb, need.vram_mb, snap, self.reserve_mb, self.vram_reserve_mb)
        metrics = {"admission_need_ram_mb": need.ram_mb, "admission_need_vram_mb": need.vram_mb}
        adm: Admission | None = None
        while adm is None:
            if should_cancel is not None and should_cancel():
                adm = Admission(stage, "cancelled", "cancelled while deferred for memory")
                break
            fallback_fits = bool(need.fallback) and not _shortfall(
                need.fallback_ram_mb, need.fallback_vram_mb, snap, self.reserve_mb, self.vram_reserve_mb)
            if self.mode == "record":
                # Measurement mode: never refuses, never waits. It still claims when
                # it can, so the ledger shows what the work would have held.
                adm = Admission(
                    stage, "admit",
                    "within budget" if not problems else f"record mode, would refuse: {'; '.join(problems)}",
                    reservation=self.book.try_reserve(
                        owner=owner, stage=stage, ram_mb=need.ram_mb, vram_mb=need.vram_mb, snapshot=snap,
                        reserve_ram_mb=self.reserve_mb, reserve_vram_mb=self.vram_reserve_mb),
                )
                break
            if not problems or (fallback_fits and not self.preserve_quality):
                use_fallback = bool(problems)
                ram = need.fallback_ram_mb if use_fallback else need.ram_mb
                vram = need.fallback_vram_mb if use_fallback else need.vram_mb
                reservation = self.book.try_reserve(
                    owner=owner, stage=stage, ram_mb=ram, vram_mb=vram, snapshot=snap,
                    reserve_ram_mb=self.reserve_mb, reserve_vram_mb=self.vram_reserve_mb)
                if reservation is not None:
                    fresh = self._read()
                    if self._headroom_after_reserve(fresh, reservation):
                        snap = fresh
                        if use_fallback:
                            adm = Admission(
                                stage, "degrade",
                                f"normal path does not fit ({'; '.join(problems)}); using fallback {need.fallback!r}",
                                need.fallback, need.quality_effect or "reduced quality; see fallback",
                                reservation=reservation)
                        else:
                            reason = (f"admitted after waiting {waited:.0f}s for memory" if waited > 0 and not problems
                                      else "within budget" if not problems
                                      else f"record mode, would refuse: {'; '.join(problems)}")
                            adm = Admission(stage, "admit", reason, reservation=reservation)
                        break
                    # Availability shrank between the reading and the claim: give it
                    # back and keep waiting -- never keep a claim the machine lost.
                    reservation.release()
                    snap = fresh
                    problems = _shortfall(need.ram_mb, need.vram_mb, snap, self.reserve_mb, self.vram_reserve_mb)
                # else: another admission holds the memory; the bounded wait decides.
            if waited >= self.max_wait_s:
                adm = Admission(stage, "fail", f"insufficient memory after waiting {waited:.0f}s: {'; '.join(problems)}")
                break
            if on_defer is not None:
                on_defer(stage, problems, waited, snap)
            self.release()                       # a stage that just ended may still hold memory
            self._sleep(self.poll_s)
            waited += self.poll_s
            snap = self._read()
            problems = _shortfall(need.ram_mb, need.vram_mb, snap, self.reserve_mb, self.vram_reserve_mb)
        adm.waited_s, adm.snapshot = waited, snap
        for k, v in (("avail_ram_before_mb", snap.avail_ram_mb), ("rss_before_mb", snap.rss_mb), ("free_vram_before_mb", snap.free_vram_mb)):
            if v is not None:
                metrics[k] = round(v, 1)
        ledger = self.book.snapshot()
        metrics["admission_reserved_ram_mb"] = ledger["reserved_ram_mb"]
        metrics["admission_reserved_vram_mb"] = ledger["reserved_vram_mb"]
        if snap.avail_ram_mb is not None:
            metrics["admission_headroom_ram_mb"] = round(snap.avail_ram_mb - ledger["reserved_ram_mb"], 1)
        if snap.free_vram_mb is not None:
            metrics["admission_headroom_vram_mb"] = round(snap.free_vram_mb - ledger["reserved_vram_mb"], 1)
        metrics["admission_waited_s"] = waited
        if waited > 0 and adm.decision == "admit":
            metrics["admission_deferred_admitted"] = 1.0
        adm.metrics = metrics
        return adm
