"""Unified real-model availability report (perception/availability.py).

Mission requirement served: "Real models must not silently fail.
Optional dependencies should use explicit skip reason / blocked state /
availability report."

Each real backend ALREADY fails honestly at construction time
(DepthBackendUnavailableError, SegmentationBackendUnavailableError,
DetectionBackendUnavailableError, the COLMAP availability probe). What
was missing is the operator-level view: WHICH real models can this
machine run right now, and for each one that cannot run, WHY -- before
constructing anything, downloading anything, or importing heavy modules.

Design rules:

  - PROBE-ONLY: dependency checks use importlib.util.find_spec (no
    module execution), checkpoints are resolved as FILES in the known
    cache locations, binaries via shutil.which. No torch import, no
    model construction, no network. Running the report twice in a row
    must be cheap and identical (tests enforce determinism).
  - EXPLICIT STATUSES: "available" only when dependency + checkpoint
    (or binary) both verifiably resolve; otherwise "blocked" with the
    specific missing piece named and an actionable remediation. Never
    a guess, never an empty result.
  - The spec table (REAL_MODEL_SPECS) records the adapter class behind
    each model -- the audit trail for "which backend implements which
    integration path".
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

#: Real-model integration paths: model -> adapter that consumes it.
#: Kept declarative so the report needs no imports from the backends.
REAL_MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "colmap": {
        "adapter": "reconstruction.backend.colmap_backend.COLMAPBackend",
        "dependency": None,  # external binary, not a python package
        "binary": "colmap",
        "task": "SfM + MVS reconstruction",
    },
    "midas": {
        "adapter": "perception.depth.midAS_backend.MiDaSDepthBackend",
        "dependency": "torch",
        "binary": None,
        "task": "monocular relative depth",
    },
    "depth_anything": {
        "adapter": "perception.depth.depth_anything_backend.DepthAnythingV2Backend",
        "dependency": "transformers",
        "binary": None,
        "task": "monocular relative depth (Depth Anything V2 Small)",
    },
    "owlvit": {
        "adapter": "perception.detection.backends.OwlVitDetector",
        "dependency": "transformers",
        "binary": None,
        "task": "open-vocabulary detection",
    },
    "sam": {
        "adapter": "perception.segmentation.sam_backend.SAMSegmentationBackend",
        "dependency": "torch",
        "binary": None,
        "task": "promptable/automatic segmentation",
    },
    "mask_rcnn": {
        "adapter": "perception.detection.maskrcnn_backend.MaskRCNNDetector",
        "dependency": "torchvision",
        "binary": None,
        "task": "object detection + instance segmentation",
    },
    "grounding_dino": {
        "adapter": "perception.detection.grounded_arch.GroundingDinoDetector",
        "dependency": "transformers",
        "binary": None,
        "task": "open-vocabulary architectural & object detection",
    },
    "florence2": {
        "adapter": "perception.detection.florence2_detector.Florence2Detector",
        "dependency": "transformers",
        "binary": None,
        "task": "second-opinion open-vocabulary object detection",
    },
    "sam2_hf": {
        "adapter": "perception.segmentation.sam2_box_prompter.Sam2BoxPrompter",
        "dependency": "transformers",
        "binary": None,
        "task": "box-prompted architectural & object instance segmentation (SAM 2.1)",
    },
    "dinov2": {
        "adapter": "perception.instances.dinov2_hf.DINOv2HFEmbedder",
        "dependency": "transformers",
        "binary": None,
        "task": "visual embeddings for cross-view association",
    },
    "depth_anything_metric": {
        "adapter": "perception.depth.depth_anything_backend.DepthAnythingV2MetricBackend",
        "dependency": "transformers",
        "binary": None,
        "task": "monocular metric indoor depth (Depth Anything V2 Metric Indoor Small)",
    },
}

#: Official SAM checkpoint filenames (as cached by torch.hub), keyed by
#: the backend's model_type. vit_b is the smallest practical default.
_SAM_CHECKPOINTS = (
    "sam_vit_b_01ec64.pth",
    "sam_vit_l_0b3195.pth",
    "sam_vit_h_4b8939.pth",
)


@dataclass(frozen=True)
class ModelAvailability:
    """One real model's verifiable availability on this machine."""

    name: str
    status: str  # "available" | "blocked"
    reason: str
    remediation: str = ""
    adapter: str = ""
    task: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "remediation": self.remediation,
            "adapter": self.adapter,
            "task": self.task,
        }


def _dependency_ok(module_name: str) -> bool:
    """True when the module is importable -- WITHOUT importing it
    (find_spec only; importing torch is neither cheap nor side-effect
    free, and the report must be a probe)."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _torch_hub_checkpoints_dir() -> Optional[Path]:
    """The torch.hub checkpoint dir, resolved without importing torch:
    $TORCH_HOME/hub/checkpoints, defaulting to ~/.cache/torch (the
    documented torch.hub default when TORCH_HOME is unset)."""
    import os

    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        return Path(torch_home) / "hub" / "checkpoints"
    return Path.home() / ".cache" / "torch" / "hub" / "checkpoints"


def _first_existing(names: List[str]) -> Optional[Path]:
    cache = _torch_hub_checkpoints_dir()
    if cache is None:
        return None
    for name in names:
        candidate = cache / name
        if candidate.is_file():
            return candidate
    return None


def _report_midas() -> ModelAvailability:
    spec = REAL_MODEL_SPECS["midas"]
    if not _dependency_ok("torch"):
        return ModelAvailability(
            name="midas", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependency missing: torch is not installed in this "
                   "environment; MiDaSDepthBackend would raise "
                   "DepthBackendUnavailableError at construction",
            remediation="pip install torch torchvision (CPU wheels suffice "
                        "for MiDaS_small)",
        )
    if not _dependency_ok("timm"):
        return ModelAvailability(
            name="midas", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependency missing: module 'timm' is not installed; the "
                   "default DPT_Hybrid torch.hub model imports it "
                   "(torch.hub.load fails with 'No module named timm')",
            remediation="pip install timm  (extra: reality-engine[perception])",
        )
    ckpt = _first_existing(["midas_small", "dpt_hybrid_384.pt",
                            "dpt_large_384.pt", "dpt_hybrid-midas-501f0c75.pt"])
    if ckpt is None:
        return ModelAvailability(
            name="midas", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependency present (torch), but no MiDaS checkpoint is "
                   "cached under the torch.hub checkpoint dir; first use "
                   "would download it (requires network)",
            remediation="pre-download: torch.hub.load('intel-isl/MiDaS', "
                        "'DPT_Hybrid', pretrained=True) -- or pass "
                        "checkpoint_path= to the backend",
        )
    return ModelAvailability(
        name="midas", status="available", adapter=spec["adapter"],
        task=spec["task"],
        reason=f"torch importable and checkpoint cached ({ckpt.name})",
    )


def _hf_hub_cache() -> Path:
    import os

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def _hf_cached(repo_id: str, weight_names: tuple) -> bool:
    """True when config.json and one of `weight_names` exist in any snapshot of the HF cache (file probe only)."""
    root = _hf_hub_cache() / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    if not root.is_dir():
        return False
    return any((snap / "config.json").exists() and any((snap / w).exists() for w in weight_names)
               for snap in root.iterdir())


def _report_transformers_model(name: str, repo_id: str, remediation: str) -> ModelAvailability:
    spec = REAL_MODEL_SPECS[name]
    base = dict(name=name, adapter=spec["adapter"], task=spec["task"])
    missing = [m for m in ("torch", "transformers") if not _dependency_ok(m)]
    if missing:
        return ModelAvailability(
            status="blocked", reason=f"dependency missing: {', '.join(missing)} not installed",
            remediation="pip install torch transformers  (extra: reality-engine[perception])", **base)
    if not _hf_cached(repo_id, ("model.safetensors", "pytorch_model.bin")):
        return ModelAvailability(
            status="blocked",
            reason=f"dependencies present, but checkpoint {repo_id} is not in the Hugging Face cache",
            remediation=remediation, **base)
    return ModelAvailability(status="available", reason=f"torch + transformers importable, {repo_id} cached", **base)


def _report_depth_anything() -> ModelAvailability:
    return _report_transformers_model(
        "depth_anything", "depth-anything/Depth-Anything-V2-Small-hf",
        "huggingface-cli download depth-anything/Depth-Anything-V2-Small-hf")


def _report_owlvit() -> ModelAvailability:
    return _report_transformers_model(
        "owlvit", "google/owlvit-base-patch32", "huggingface-cli download google/owlvit-base-patch32")


def _report_sam() -> ModelAvailability:
    spec = REAL_MODEL_SPECS["sam"]
    if not _dependency_ok("torch"):
        return ModelAvailability(
            name="sam", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependency missing: torch is not installed; "
                   "SAMSegmentationBackend would raise "
                   "SegmentationBackendUnavailableError",
            remediation="pip install torch",
        )
    if not _dependency_ok("segment_anything"):
        return ModelAvailability(
            name="sam", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependency missing: the segment_anything package is not "
                   "installed",
            remediation="pip install git+https://github.com/facebookresearch/"
                        "segment-anything.git",
        )
    ckpt = _first_existing(list(_SAM_CHECKPOINTS))
    if ckpt is None:
        return ModelAvailability(
            name="sam", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependencies present, but no SAM checkpoint (vit_b/vit_l/"
                   "vit_h) is cached under the torch.hub checkpoint dir",
            remediation="pre-download e.g. sam_vit_b_01ec64.pth from "
                        "dl.fbaipublicfiles.com/segment_anything into the "
                        "torch.hub checkpoints dir, or pass checkpoint_path=",
        )
    return ModelAvailability(
        name="sam", status="available", adapter=spec["adapter"],
        task=spec["task"],
        reason=f"torch + segment_anything importable, checkpoint cached "
               f"({ckpt.name})",
    )


def _report_mask_rcnn() -> ModelAvailability:
    spec = REAL_MODEL_SPECS["mask_rcnn"]
    if not _dependency_ok("torchvision"):
        if not _dependency_ok("torch"):
            return ModelAvailability(
                name="mask_rcnn", status="blocked", adapter=spec["adapter"],
                task=spec["task"],
                reason="dependencies missing: torch and torchvision are not "
                       "installed",
                remediation="pip install torch torchvision",
            )
        return ModelAvailability(
            name="mask_rcnn", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependency missing: torchvision is not installed (torch "
                   "is)",
            remediation="pip install torchvision",
        )
    ckpt = _first_existing(["maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"])
    if ckpt is None:
        return ModelAvailability(
            name="mask_rcnn", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="dependencies present, but the COCO_V1 weights "
                   "(maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth) are not "
                   "cached; construction would attempt a download",
            remediation="pre-download via torchvision (the URL is "
                        "torchvision's), or set weights_download_root",
        )
    return ModelAvailability(
        name="mask_rcnn", status="available", adapter=spec["adapter"],
        task=spec["task"],
        reason=f"torchvision importable, COCO weights cached ({ckpt.name})",
    )


def _report_colmap() -> ModelAvailability:
    spec = REAL_MODEL_SPECS["colmap"]
    from reconstruction.backend import locate

    path = locate.which("colmap")
    if path is None:
        return ModelAvailability(
            name="colmap", status="blocked", adapter=spec["adapter"],
            task=spec["task"],
            reason="binary not found on PATH or in known COLMAP locations; COLMAPBackend's availability "
                   f"probe would report unavailable. {locate.not_found_message('colmap')}",
            remediation="install COLMAP (CUDA build for GPU MVS), then put it on PATH or set "
                        "REALITY_COLMAP_PATH to colmap.exe",
        )
    # A binary on PATH is not a working binary: a distro package with an unresolved shared library exists but cannot start,
    # and every reconstruction then silently degrades to the single-image hypothesis. Prove it runs.
    # Distinct, machine-readable failure modes: nonzero_exit (incl. a loader error), timeout, os_error (not executable / vanished).
    failure: str | None = None
    version: str | None = None
    try:
        proc = subprocess.run([path, "help"], capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            failure = f"nonzero_exit({proc.returncode}): {detail[0] if detail else 'no output'}"
        else:
            first = (proc.stdout or proc.stderr or "").strip().splitlines()
            version = first[0] if first else None
    except subprocess.TimeoutExpired:
        failure = "timeout(30s): `colmap help` did not return"
    except OSError as exc:
        failure = f"os_error: {exc}"
    except subprocess.SubprocessError as exc:
        failure = f"subprocess_error: {exc!r}"
    if failure is not None:
        return ModelAvailability(
            name="colmap", status="blocked", adapter=spec["adapter"], task=spec["task"],
            reason=f"binary found on PATH ({path}) but it does not run: {failure}",
            remediation="install the missing runtime library (see the message above) or a complete COLMAP build, "
                        "and check that `colmap help` exits 0",
        )
    return ModelAvailability(
        name="colmap", status="available", adapter=spec["adapter"],
        task=spec["task"], reason=f"binary found on PATH and runs ({path}; {version or 'version unreported'})",
    )


def _report_grounding_dino() -> ModelAvailability:
    return _report_transformers_model(
        "grounding_dino", "IDEA-Research/grounding-dino-tiny",
        "huggingface-cli download IDEA-Research/grounding-dino-tiny")


def _report_florence2() -> ModelAvailability:
    return _report_transformers_model(
        "florence2", "florence-community/Florence-2-base",
        "huggingface-cli download florence-community/Florence-2-base")


def _report_sam2_hf() -> ModelAvailability:
    return _report_transformers_model(
        "sam2_hf", "facebook/sam2.1-hiera-small",
        "huggingface-cli download facebook/sam2.1-hiera-small")


def _report_dinov2() -> ModelAvailability:
    return _report_transformers_model(
        "dinov2", "facebook/dinov2-small",
        "huggingface-cli download facebook/dinov2-small")


def _report_depth_anything_metric() -> ModelAvailability:
    return _report_transformers_model(
        "depth_anything_metric", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "huggingface-cli download depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")


_REPORTERS = {
    "colmap": _report_colmap,
    "midas": _report_midas,
    "depth_anything": _report_depth_anything,
    "depth_anything_metric": _report_depth_anything_metric,
    "owlvit": _report_owlvit,
    "sam": _report_sam,
    "sam2_hf": _report_sam2_hf,
    "mask_rcnn": _report_mask_rcnn,
    "grounding_dino": _report_grounding_dino,
    "florence2": _report_florence2,
    "dinov2": _report_dinov2,
}


def report_real_models() -> List[ModelAvailability]:
    """Probe every real-model integration path and report verifiable
    availability, with explicit reasons and remediation for anything
    blocked. Side-effect free: no imports of the model stacks, no model
    construction, no downloads, no network. Deterministic and cheap by
    construction."""
    return [_REPORTERS[name]() for name in sorted(_REPORTERS)]


def real_models_by_name() -> Dict[str, ModelAvailability]:
    """`report_real_models()` keyed by model name, for direct lookup."""
    return {m.name: m for m in report_real_models()}
