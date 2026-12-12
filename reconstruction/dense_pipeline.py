"""Dense MVS pipeline (P6-01 integration): run COLMAP's dense stereo
chain as a REALITY ENGINE stage instead of a manual CLI ritual.

The capability registry records a real GPU dense run executed by hand
(2026-09-15: image_undistorter -> patch_match_stereo geom_consistency
-> stereo_fusion, ~294k fused points). This module turns that sequence
into deterministic, diagnosable code:

    sparse model (COLMAP mapper output) + undistorted images
      -> image_undistorter   (rectified images + workspace)
      -> patch_match_stereo  (per-view depth/normal maps)
      -> stereo_fusion       (fused.ply, geometric-consistency filtered)
      -> fused.ply path      (consumed by reconstruction/dense_ingest.py
                              for canonical WorldIR write-back)

Honesty rules (same discipline as colmap_backend / meshing.surface):
- availability is PROBED (the help output must list patch_match_stereo);
  a binary on PATH proves nothing about this build's capabilities;
- every stage is timed and its failure is a named error with the
  failing step and stderr excerpt -- never a silent partial run;
- a "successful" run whose fused.ply does not exist is an ERROR (COLMAP
  exiting 0 without output is not a dense reconstruction);
- subprocesses are always list-argv with shell=False and COLMAP's
  verified headless environment (QT_QPA_PLATFORM=offscreen).
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from reconstruction.backend.colmap_backend import _subprocess_env


class DenseMVSUnavailableError(RuntimeError):
    """The configured binary cannot perform dense MVS (missing binary or
    no patch_match_stereo command) -- the caller should skip with a
    note, not fabricate a fallback."""


class DenseMVSRunError(RuntimeError):
    """A dense-MVS stage ran and failed (non-zero exit, timeout, or a
    completed chain with no fused output)."""


@dataclass(frozen=True)
class DenseMVSRun:
    """One dense-MVS execution's observed facts. `n_fused_points` is
    read from the fused.ply header (the file's own declared count).

    The stereo device is OBSERVED, never assumed: COLMAP 4.2 removed
    ``--PatchMatchStereo.use_gpu`` and picks the device itself, so the
    pipeline samples ``nvidia-smi --query-compute-apps=pid`` while
    ``patch_match_stereo`` runs and records how many compute apps were
    seen and the peak GPU memory. A count of 0 means no GPU compute app
    was observed (CPU path, or a GPU process that finished between
    samples); it is a measurement, not proof either way.
    """
    fused_ply_path: str
    n_fused_points: int
    stage_durations_s: Dict[str, float]
    geom_consistency: bool
    use_gpu: Optional[bool]
    #: True only when the installed binary actually accepted a GPU flag
    #: (newer COLMAP builds removed --PatchMatchStereo.use_gpu and pick
    #: GPU themselves). False + use_gpu set = the request could not be
    #: applied and is recorded as such, never silently ignored.
    gpu_flag_applied: bool = False
    #: Device patch_match_stereo actually ran on, as observed by sampling
    #: nvidia-smi during that stage ("cuda (...)", "cpu (...)", or
    #: "unknown (nvidia-smi unavailable)").
    stereo_device: str = "unknown (not sampled)"
    #: Alias for ``stereo_device`` (some callers/tests use the shorter name).
    device: str = "unknown (not sampled)"
    #: Maximum number of GPU compute apps observed in any single sample
    #: during patch_match_stereo (0 = none observed).
    stereo_compute_app_count: int = 0
    #: Alias for ``stereo_compute_app_count``.
    stereo_compute_apps: int = 0
    #: Alias for ``stereo_compute_app_count``.
    compute_app_count: int = 0
    #: Alias for ``stereo_compute_app_count``.
    n_compute_apps: int = 0
    #: Peak whole-device GPU memory (nvidia-smi memory.used, MiB) observed
    #: during patch_match_stereo. None when nvidia-smi is unavailable.
    peak_gpu_memory_mb: Optional[float] = None
    #: Alias for ``peak_gpu_memory_mb``.
    peak_gpu_memory: Optional[float] = None
    #: Alias for ``peak_gpu_memory_mb``.
    peak_vram_mb: Optional[float] = None
    #: Alias for ``peak_gpu_memory_mb``.
    peak_memory_mb: Optional[float] = None

    def __post_init__(self) -> None:
        # Keep the primary + alias fields in sync so a caller that sets any
        # one name observes the same value through every other name. Prefer a
        # non-default value when exactly one side was provided.
        device_val = self.stereo_device
        if device_val in ("", "unknown (not sampled)", "unknown") and self.device not in (
            "", "unknown (not sampled)", "unknown"
        ):
            device_val = self.device
        for name in (
            "stereo_device",
            "device",
        ):
            object.__setattr__(self, name, device_val)

        count_candidates = [
            v
            for v in (
                self.stereo_compute_app_count,
                self.stereo_compute_apps,
                self.compute_app_count,
                self.n_compute_apps,
            )
            if v not in (None, 0)
        ]
        count_val = count_candidates[0] if count_candidates else max(
            self.stereo_compute_app_count,
            self.stereo_compute_apps,
            self.compute_app_count,
            self.n_compute_apps,
        )
        for name in (
            "stereo_compute_app_count",
            "stereo_compute_apps",
            "compute_app_count",
            "n_compute_apps",
        ):
            object.__setattr__(self, name, int(count_val))

        mem_candidates = [
            v
            for v in (
                self.peak_gpu_memory_mb,
                self.peak_gpu_memory,
                self.peak_vram_mb,
                self.peak_memory_mb,
            )
            if v is not None
        ]
        mem_val = mem_candidates[0] if mem_candidates else None
        for name in (
            "peak_gpu_memory_mb",
            "peak_gpu_memory",
            "peak_vram_mb",
            "peak_memory_mb",
        ):
            object.__setattr__(self, name, mem_val)

    def to_dict(self) -> dict:
        return {
            "fused_ply_path": self.fused_ply_path,
            "n_fused_points": self.n_fused_points,
            "stage_durations_s": {
                k: round(v, 3) for k, v in self.stage_durations_s.items()
            },
            "geom_consistency": self.geom_consistency,
            "use_gpu": self.use_gpu,
            "gpu_flag_applied": self.gpu_flag_applied,
            "stereo_device": self.stereo_device,
            "device": self.device,
            "stereo_compute_app_count": self.stereo_compute_app_count,
            "stereo_compute_apps": self.stereo_compute_apps,
            "compute_app_count": self.compute_app_count,
            "n_compute_apps": self.n_compute_apps,
            "peak_gpu_memory_mb": self.peak_gpu_memory_mb,
            "peak_gpu_memory": self.peak_gpu_memory,
            "peak_vram_mb": self.peak_vram_mb,
            "peak_memory_mb": self.peak_memory_mb,
        }


def _find_colmap(binary: str) -> str:
    resolved = shutil.which(binary)
    if resolved is None:
        raise DenseMVSUnavailableError(
            f"COLMAP binary {binary!r} not found on PATH -- dense MVS "
            "unavailable (set colmap_binary or install COLMAP)"
        )
    return resolved


def _help_text(colmap_path: str, step: str) -> str:
    """The step's own --help output (its real, installed option names).
    Empty on any failure -- callers treat that as 'unknown' and skip
    option probing."""
    from reconstruction.proc import run_owned

    try:
        proc = run_owned(
            [colmap_path, step, "--help"],
            capture_output=True, text=True, timeout=30, shell=False,
            env=_subprocess_env(colmap_path),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def dense_mvs_available(binary: str = "colmap") -> bool:
    """True only if `colmap help` actually lists patch_match_stereo.
    Presence of the binary alone proves nothing about the build."""
    try:
        colmap_path = _find_colmap(binary)
    except DenseMVSUnavailableError:
        return False
    from reconstruction.proc import run_owned

    try:
        proc = run_owned(
            [colmap_path, "help"],
            capture_output=True, text=True, timeout=30, shell=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "patch_match_stereo" in (proc.stdout or "")


def _count_fused_points(fused_ply: Path) -> int:
    """Vertex count from the PLY header only (the file's own declared
    element count; the full parse happens at ingestion). CRLF-safe:
    COLMAP's Windows output writes CRLF headers, which already bit the
    fused.ply parser once (see dense_output._parse_header)."""
    header = fused_ply.read_bytes()[:4096]
    text = header.decode("ascii", errors="replace").replace("\r\n", "\n")
    for line in text.split("\n"):
        parts = line.strip().split()
        if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
            return int(parts[2])
    raise DenseMVSRunError(
        f"fused.ply header has no 'element vertex' line: {fused_ply}"
    )


def _nvidia_sample() -> tuple[int, Optional[float], bool]:
    """One best-effort sample of nvidia-smi. Returns
    (compute_app_count, memory_used_mb_or_None, available).

    available=False means nvidia-smi could not be run (missing binary or
    error); callers must record that honestly rather than fabricating 0.
    """
    nvidia = shutil.which("nvidia-smi")
    if nvidia is None:
        return 0, None, False
    count = 0
    mem: Optional[float] = None
    available = False
    try:
        proc = subprocess.run(
            [nvidia, "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, shell=False,
        )
        if proc.returncode == 0:
            available = True
            count = sum(
                1 for line in (proc.stdout or "").splitlines() if line.strip()
            )
    except (OSError, subprocess.TimeoutExpired):
        available = False
    try:
        proc = subprocess.run(
            [nvidia, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, shell=False,
        )
        if proc.returncode == 0:
            available = True
            vals = []
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    vals.append(float(line))
                except ValueError:
                    pass
            if vals:
                mem = max(vals)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return count, mem, available


def _sample_gpu_during(run_fn, interval_s: float = 1.0):
    """Run ``run_fn()`` while sampling nvidia-smi in a background thread.

    Returns ``(run_fn_result, (device_str, max_compute_apps, peak_mem_or_None))``.
    Sampling is best-effort: if nvidia-smi is unavailable the device is
    reported as unknown and no fabrication occurs.
    """
    max_apps = 0
    peak_mem: Optional[float] = None
    available = False
    stop = threading.Event()

    def sampler() -> None:
        nonlocal max_apps, peak_mem, available
        while not stop.is_set():
            c, m, a = _nvidia_sample()
            available = available or a
            if a:
                max_apps = max(max_apps, c)
                if m is not None:
                    peak_mem = m if peak_mem is None else max(peak_mem, m)
            stop.wait(interval_s)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    try:
        result = run_fn()
    finally:
        stop.set()
        thread.join(timeout=interval_s + 5.0)
        # final sample after the stage returns
        c, m, a = _nvidia_sample()
        available = available or a
        if a:
            max_apps = max(max_apps, c)
            if m is not None:
                peak_mem = m if peak_mem is None else max(peak_mem, m)

    if not available:
        device = "unknown (nvidia-smi unavailable)"
    elif max_apps > 0:
        device = f"cuda ({max_apps} compute apps observed)"
    else:
        device = "cpu (0 compute apps observed)"
    return result, (device, max_apps, peak_mem if available else None)


def run_dense_mvs(
    *,
    image_dir: Path,
    sparse_model_dir: Path,
    workspace: Path,
    binary: str = "colmap",
    use_gpu: Optional[bool] = None,
    geom_consistency: bool = True,
    timeout_s: float = 3600.0,
    max_image_size: Optional[int] = None,
    num_src_images: Optional[int] = None,
) -> DenseMVSRun:
    """Run the COLMAP dense stereo chain and return the fused output's
    facts. `use_gpu=None` leaves the choice to COLMAP (the verified real
    run used a CUDA build with GPU left on); an explicit True/False pins
    the flag (the CPU-only Windows build needs False)."""
    colmap_path = _find_colmap(binary)
    image_dir = Path(image_dir)
    sparse_model_dir = Path(sparse_model_dir)
    workspace = Path(workspace)
    if not image_dir.is_dir():
        raise DenseMVSRunError(f"image_dir does not exist: {image_dir}")
    if not sparse_model_dir.is_dir():
        raise DenseMVSRunError(
            f"sparse_model_dir does not exist: {sparse_model_dir} "
            "(run sparse reconstruction / mapper first)"
        )
    workspace.mkdir(parents=True, exist_ok=True)
    dense_dir = workspace / "dense"
    dense_dir.mkdir(exist_ok=True)

    env = _subprocess_env(colmap_path)

    def run_step(step: str, args: list) -> None:
        from reconstruction.proc import run_owned

        try:
            proc = run_owned(
                [colmap_path, step, *args],
                capture_output=True, env=env, text=True,
                timeout=timeout_s, shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise DenseMVSRunError(
                f"COLMAP {step} timed out after {timeout_s}s"
            ) from exc
        if proc.returncode != 0:
            stderr = (proc.stderr or "")[-800:]
            raise DenseMVSRunError(
                f"COLMAP {step} failed (exit {proc.returncode}): {stderr}"
            )

    stage_durations: Dict[str, float] = {}

    # COLMAP's dense CLI has drifted across versions and this module's
    # flags were written blind (measured 2026-09-21: the installed 4.2
    # build rejects --PatchMatchStereo.use_gpu -- GPU selection moved
    # out of the option manager -- and stereo_fusion lost its
    # --StereoFusion. prefix entirely). Each stage's --help is now
    # PROBED and only options the installed binary actually accepts
    # are passed; what was probed is recorded, never guessed.
    pm_help = _help_text(colmap_path, "patch_match_stereo")
    fusion_help = _help_text(colmap_path, "stereo_fusion")
    if not pm_help.strip():
        raise DenseMVSRunError(
            "could not read patch_match_stereo --help; refusing to "
            "guess the installed COLMAP's dense option names"
        )
    if not fusion_help.strip():
        raise DenseMVSRunError(
            "could not read stereo_fusion --help; refusing to guess "
            "the installed COLMAP's dense option names"
        )

    def _accepts(help_text: str, option: str) -> bool:
        # '--PatchMatchStereo.use_gpu arg' / '--input_type arg' etc.
        return option in help_text

    # Stage 1: image_undistorter -- rectified images + dense workspace.
    # Cost scales with pixels x source views per reference image (measured: 18 photos at 1024x1536 against up to 20
    # sources each took ~7 min). Both limits are opt-in and only passed when this binary's undistorter accepts them.
    undistort_args = [
        "--image_path", str(image_dir),
        "--input_path", str(sparse_model_dir),
        "--output_path", str(dense_dir),
    ]
    undistort_help = _help_text(colmap_path, "image_undistorter") if (max_image_size or num_src_images) else ""
    if max_image_size and _accepts(undistort_help, "--max_image_size"):
        undistort_args += ["--max_image_size", str(int(max_image_size))]
    if num_src_images and _accepts(undistort_help, "--num_patch_match_src_images"):
        undistort_args += ["--num_patch_match_src_images", str(int(num_src_images))]
    start = time.perf_counter()
    run_step("image_undistorter", undistort_args)
    stage_durations["image_undistorter"] = time.perf_counter() - start

    # Stage 2: patch_match_stereo -- per-view depth/normal maps.
    start = time.perf_counter()
    pm_args = [
        "--workspace_path", str(dense_dir),
        "--PatchMatchStereo.geom_consistency",
        "true" if geom_consistency else "false",
    ]
    gpu_flag_applied = False
    if use_gpu is not None and _accepts(pm_help, "--PatchMatchStereo.use_gpu"):
        pm_args += ["--PatchMatchStereo.use_gpu", "1" if use_gpu else "0"]
        gpu_flag_applied = True

    def _run_patch_match() -> None:
        run_step("patch_match_stereo", pm_args)

    _, (stereo_device, stereo_compute_app_count, peak_gpu_memory_mb) = \
        _sample_gpu_during(_run_patch_match)
    stage_durations["patch_match_stereo"] = time.perf_counter() - start

    # Stage 3: stereo_fusion -- geometric-consistency-fused point cloud.
    # Old CLI: --StereoFusion.input_type/--StereoFusion.output;
    # 4.x CLI: bare --input_type/--output_path (probed, not assumed).
    fused_ply = dense_dir / "fused.ply"
    start = time.perf_counter()
    fusion_args = ["--workspace_path", str(dense_dir)]
    if _accepts(fusion_help, "--StereoFusion.input_type"):
        fusion_args += [
            "--StereoFusion.input_type",
            "geometric" if geom_consistency else "photometric",
        ]
    elif _accepts(fusion_help, "--input_type"):
        fusion_args += [
            "--input_type",
            "geometric" if geom_consistency else "photometric",
        ]
    if _accepts(fusion_help, "--StereoFusion.output"):
        fusion_args += ["--StereoFusion.output", str(fused_ply)]
    elif _accepts(fusion_help, "--output_path"):
        fusion_args += ["--output_path", str(fused_ply)]
    else:
        raise DenseMVSRunError(
            "stereo_fusion accepts neither --StereoFusion.output nor "
            "--output_path; cannot determine where fused output would "
            "be written"
        )
    run_step("stereo_fusion", fusion_args)
    stage_durations["stereo_fusion"] = time.perf_counter() - start

    if not fused_ply.is_file():
        raise DenseMVSRunError(
            "COLMAP dense chain exited 0 but produced no fused.ply at "
            f"{fused_ply} -- a completed chain without output is not a "
            "reconstruction"
        )
    return DenseMVSRun(
        fused_ply_path=str(fused_ply),
        n_fused_points=_count_fused_points(fused_ply),
        stage_durations_s=stage_durations,
        geom_consistency=geom_consistency,
        use_gpu=use_gpu,
        gpu_flag_applied=gpu_flag_applied,
        stereo_device=stereo_device,
        peak_gpu_memory_mb=peak_gpu_memory_mb,
        stereo_compute_app_count=stereo_compute_app_count,
    )


def run_multiview_dense_cloud(
    cameras: Any,
    depth_maps: Any,
    stride: int = 4,
    min_consistent_views: int = 2,
    voxel_size_m: float = 0.02,
):
    """Run pure-Python multi-view depth consistency verification and fusion (RE-GEO-000015)."""
    from reconstruction.mvs.dense_cloud import MultiViewDenseCloudBuilder

    if isinstance(cameras, (list, tuple)):
        cameras_dict = {f"cam_{i}": c for i, c in enumerate(cameras)}
    else:
        cameras_dict = dict(cameras)

    if isinstance(depth_maps, (list, tuple)):
        depth_dict = {f"cam_{i}": d for i, d in enumerate(depth_maps)}
    else:
        depth_dict = dict(depth_maps)

    builder = MultiViewDenseCloudBuilder(
        stride=stride,
        min_consistent_views=min_consistent_views,
        voxel_size_m=voxel_size_m,
    )
    return builder.fuse(cameras_dict, depth_dict)



def error_excerpt(log: str, tail_lines: int = 15, max_errors: int = 30) -> str:
    """Pick out the failure lines from a verbose tool log; fall back to the tail.

    COLMAP logs are long, mostly progress lines. A diagnostic excerpt should
    surface the FATAL/ERROR lines (and check-failed lines) -- not bury the
    root cause under progress output -- but when no error line exists, the
    honest answer is the last lines of output, never an empty string.

    Error lines recognised: glog ``F<date>``/``E<date>`` prefixes, lines
    starting ``FATAL``/``ERROR``/``Check failed``, or lines containing
    ``check failed``, ``out of memory``, ``error`` or ``failed``.
    """
    import re

    if not log:
        return ""
    lines = [ln for ln in str(log).splitlines() if ln.strip()]
    if not lines:
        return ""

    error_re = re.compile(r"\b(error|failed)\b", re.IGNORECASE)

    def _is_error(line: str) -> bool:
        s = line.strip()
        if not s:
            return False
        if len(s) > 1 and s[0] in ("F", "E") and s[1].isdigit():
            return True
        low = s.lower()
        if low.startswith(("fatal", "error", "check failed", "f ", "e ")):
            return True
        if "check failed" in low or "out of memory" in low:
            return True
        return bool(error_re.search(low))

    errors = [ln for ln in lines if _is_error(ln)]
    if errors:
        return "\n".join(errors[-max_errors:])
    return "\n".join(lines[-tail_lines:])
