"""Minimal model/checkpoint registry (mapping campaign P0.3).

Today the repo's model acquisition is implicit: MiDaS downloads via
`torch.hub` (with an explicit trust decision, see
`perception/depth/midAS_backend.py`), torchvision models pull weights via
the torchvision weights API (same default cache), and SAM needs a torch-hub
cache seeded by hand. Nothing records **what** a backend needs, **where**
it lands on disk, or **how to verify it** -- so "did the model actually
load, from where, verified by hash?" is unanswerable, and offline
reproducibility is accidental rather than declared.

This module is deliberately NOT a model marketplace: it is one dict-shaped
fact source backends consult, plus a checker that answers "is the
checkpoint present and hash-verified?" for a declared entry. Backends that
manage their own acquisition (torchvision/torch.hub) call
`record_pretrained` after loading so a run's report can state the exact
acquisition without this module performing any download itself.

Registry format (a frozen dataclass, not a dict of loose strings):

    ModelSpec(name, task, source, checkpoint, sha256=None,
              framework="", license="", input_contract="", output_contract="")

Lifecycle: `lifecycle(name)` is the one word for how far an engine is (`LIFECYCLE`). It is computed from
evidence each time and stored nowhere, so it cannot be set here by hand.

`checkpoint_for`/`record_pretrained` keep the acquisition path in one
place; `verify_checkpoint` gives offline users a real hash gate.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Dict, NamedTuple, Optional

#: torch/torchvision's default checkpoint cache -- where a plain
#: weights-API load lands (torch.hub.set_dir's default layout).
_TORCH_HOME = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
#: Hugging Face hub cache (transformers `from_pretrained` layout).
_HF_HOME = Path.home() / ".cache" / "huggingface" / "hub"


@dataclass(frozen=True)
class ModelSpec:
    """One declared model/checkpoint. `source` is where the weights came
    from ("torchvision", "torch.hub:intel-isl/MiDaS", "manual"); where the
    binary lands is `checkpoint` (resolved, may not exist yet)."""

    name: str
    task: str
    source: str
    checkpoint: Optional[Path]  # None for non-learned (heuristic) entries
    sha256: Optional[str] = None
    framework: str = "torch"
    license: str = ""
    commercial_ok: bool = True
    measured_vram_mb: float = 0.0
    status: str = "active"  # "active" | "candidate" | "deprecated"
    input_contract: str = ""
    output_contract: str = ""
    version: str = ""
    architecture: str = ""
    device_compatibility: tuple[str, ...] = ("cpu", "cuda")
    init_cost_s: Optional[float] = None
    inference_cost_s: Optional[float] = None
    integration_status: str = "implemented_and_tested"
    known_limitations: str = ""
    #: declared planning figures (NOT measurements) used by engine.hardware.model_gate; None = unknown = not allowed
    vram_need_mb: int | None = None
    ram_need_mb: int | None = None
    size_mb: int | None = None  # download size in MB

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "version": self.version,
            "task": self.task,
            "architecture": self.architecture,
            "source": self.source,
            "checkpoint": str(self.checkpoint) if self.checkpoint is not None else None,
            "framework": self.framework,
            "license": self.license,
            "commercial_ok": self.commercial_ok,
            "device_compatibility": list(self.device_compatibility),
            "measured_vram_mb": self.measured_vram_mb,
            "vram_need_mb": self.vram_need_mb,
            "ram_need_mb": self.ram_need_mb,
            "size_mb": self.size_mb,
            "init_cost_s": self.init_cost_s,
            "inference_cost_s": self.inference_cost_s,
            "status": self.status,
            "integration_status": self.integration_status,
            "input_contract": self.input_contract,
            "output_contract": self.output_contract,
            "known_limitations": self.known_limitations,
            "present": self.checkpoint is not None and self.checkpoint.exists(),
            "lifecycle": lifecycle(self.name).state,
        }
        if self.sha256:
            d["sha256"] = self.sha256
        if self.checkpoint is not None and self.checkpoint.exists() and self.sha256:
            d["sha256_verified"] = _hash_matches(self.checkpoint, self.sha256)
        return d


#: The registry. Backends add/lookup here; tests may mutate a copy.
_REGISTRY: Dict[str, ModelSpec] = {}


def record_pretrained(
    name: str,
    task: str,
    source: str,
    checkpoint: Path,
    sha256: Optional[str] = None,
    **kwargs,
) -> ModelSpec:
    """Register (or re-register) a pretrained model's acquisition facts.
    Called by backends after a real load so reports can state provenance;
    never performs a download.

    A declared model keeps its declaration (licence, source = evidence identity, VRAM, status): a load only adds where the
    weights are and how they were loaded."""
    declared = globals().get("DECLARED", {}).get(name)
    if declared is not None:
        spec = replace(declared, checkpoint=checkpoint, sha256=declared.sha256 or sha256,
                       framework=kwargs.get("framework", declared.framework))
    else:
        spec = ModelSpec(name=name, task=task, source=source, checkpoint=checkpoint, sha256=sha256, **kwargs)
    _REGISTRY[name] = spec
    return spec


def get(name: str) -> Optional[ModelSpec]:
    return _REGISTRY.get(name)


def all_specs() -> Dict[str, ModelSpec]:
    return dict(_REGISTRY)


def default_cache_dir() -> Path:
    """torch/torchvision's default checkpoint cache -- where a plain
    `pretrained=True`-style load lands. Exposed so backends can both
    pre-check availability and report the path."""
    return _TORCH_HOME


def checkpoint_for(name: str, cache_dir: Optional[Path] = None) -> Optional[Path]:
    """Return the on-disk checkpoint path for `name` if present in the
    cache (torchvision layout), else None. Purely a lookup -- no download."""
    base = cache_dir or _TORCH_HOME
    candidates = sorted(base.glob(f"{name}*"))
    return candidates[0] if candidates else None


def verify_checkpoint(path: Path, expected_sha256: str) -> bool:
    """Stream-hash `path` and compare to `expected_sha256`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected_sha256.lower()


class CheckpointMismatch(RuntimeError):
    """A checkpoint's bytes do not match the sha256 declared for it in the registry."""


def require_verified(path: Path) -> None:
    """Call before loading weights from `path`. Raises `CheckpointMismatch` when a registry entry
    for this exact file declares a sha256 that the bytes do not match. Files with no declared
    hash pass (nothing to compare to); the registry report shows which those are."""
    p = Path(path)
    for spec in _REGISTRY.values():
        if spec.sha256 and spec.checkpoint is not None and Path(spec.checkpoint) == p:
            if not verify_checkpoint(p, spec.sha256):
                raise CheckpointMismatch(f"{p} does not match declared sha256 for {spec.name}")


# Default declared models across perception, depth, and matching
_DEFAULT_MODELS = [
    ModelSpec(
        name="midas_dpt_hybrid",
        task="monocular_depth",
        source="torch.hub:intel-isl/MiDaS",
        checkpoint=_TORCH_HOME / "dpt_hybrid_384.pt",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=1200.0,
        status="active",
        input_contract="RGB image (3, H, W) normalized",
        output_contract="Relative inverse depth map (H, W)",
    ),
    ModelSpec(
        name="midas_small",
        task="monocular_depth",
        source="torch.hub:intel-isl/MiDaS",
        checkpoint=_TORCH_HOME / "midas_v21_small_256.pt",
        license="MIT",
        commercial_ok=True,
        measured_vram_mb=350.0,
        status="active",
        input_contract="RGB image (3, 256, 256)",
        output_contract="Relative depth map (256, 256)",
    ),
    ModelSpec(
        name="maskrcnn_resnet50_fpn",
        task="instance_segmentation",
        source="torchvision:models.detection.maskrcnn_resnet50_fpn",
        checkpoint=_TORCH_HOME / "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth",
        license="BSD-3-Clause",
        commercial_ok=True,
        measured_vram_mb=900.0,
        status="active",
        input_contract="RGB image tensor [0, 1]",
        output_contract="Boxes, labels, scores, masks",
    ),
    ModelSpec(
        name="sam_vit_h",
        task="promptable_segmentation",
        source="manual:meta/segment-anything",
        checkpoint=_TORCH_HOME / "sam_vit_h_4b8939.pth",
        sha256="a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=2500.0,
        status="active",
        input_contract="RGB image (1024, 1024)",
        output_contract="Binary masks (N, H, W)",
    ),
    ModelSpec(
        name="sam_vit_b",
        task="promptable_segmentation",
        source="manual:meta/segment-anything",
        checkpoint=_TORCH_HOME / "sam_vit_b_01ec64.pth",
        sha256="ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=950.0,
        status="active",
        input_contract="RGB image (1024, 1024)",
        output_contract="Binary masks (N, H, W)",
    ),
    ModelSpec(
        name="lightglue_aliked",
        task="feature_matching",
        # the file kornia's ALIKED.from_pretrained("aliked-n16") downloads (perception/engine_adapters.py)
        source="url:https://huggingface.co/kornia/aliked/resolve/main/aliked-n16.pth",
        checkpoint=_TORCH_HOME / "aliked-n16.pth",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=450.0,
        status="candidate",
        input_contract="Keypoints and descriptors from two views",
        output_contract="Correspondences and match confidence",
    ),
    ModelSpec(
        name="dedode",
        task="feature_matching",
        # the detector kornia's DeDoDe.from_pretrained("L-upright", ...) downloads (reconstruction/matching/dedode.py)
        source="url:https://github.com/Parskatt/DeDoDe/releases/download/dedode_pretrained_models/dedode_detector_L.pth",
        checkpoint=_TORCH_HOME / "dedode_detector_L.pth",
        license="MIT",
        commercial_ok=True,
        measured_vram_mb=600.0,
        status="candidate",
        input_contract="Paired RGB images",
        output_contract="Sparse tie points and matching scores",
    ),
    ModelSpec(
        name="xfeat",
        task="feature_extraction",
        source="github:verlab/accelerated_features",
        checkpoint=_TORCH_HOME / "xfeat.pt",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=350.0,
        status="candidate",
        input_contract="Single or stereo RGB image",
        output_contract="Keypoints and 64-d local descriptors",
    ),
    ModelSpec(
        name="heuristic_depth_prior",
        task="metric_depth",
        source="internal:perception.depth.metric_depth_backend",
        checkpoint=None,
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=0.0,  # CPU-only numpy heuristic: no model weights, no GPU use
        status="candidate",
        input_contract="RGB image + optional camera intrinsics",
        output_contract="Heuristic depth-like prior in an arbitrary relative scale (H, W), not metres; scale_state='relative'",
    ),
    ModelSpec(
        name="depth_anything_v2",
        task="monocular_depth",
        source="huggingface:depth-anything/Depth-Anything-V2-Small-hf",  # perception/depth/depth_anything_backend.py
        checkpoint=_HF_HOME / "models--depth-anything--Depth-Anything-V2-Small-hf",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=1100.0,
        status="candidate",
        input_contract="RGB image (H, W, 3)",
        output_contract="Affinity-aligned relative depth map",
    ),
    ModelSpec(
        name="depth_anything_v2_metric_indoor",
        task="metric_depth",
        source="huggingface:depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        checkpoint=_HF_HOME / "models--depth-anything--Depth-Anything-V2-Metric-Indoor-Small-hf",
        license="undeclared",
        commercial_ok=False,
        measured_vram_mb=240.0,
        status="candidate",
        input_contract="RGB image (H, W, 3)",
        output_contract="Metric depth map in meters (H, W)",
    ),
    ModelSpec(
        name="owlvit_base_patch32",
        task="open_vocabulary_detection",
        source="huggingface:google/owlvit-base-patch32",
        checkpoint=_HF_HOME / "models--google--owlvit-base-patch32",
        license="Apache-2.0",
        commercial_ok=True,
        status="active",  # perception/detection/backends.py OwlVitDetector
        input_contract="RGB image + text queries",
        output_contract="Boxes + per-query scores",
    ),
    ModelSpec(
        name="owlv2_base_patch16",
        task="open_vocabulary_detection",
        source="huggingface:google/owlv2-base-patch16-ensemble",
        checkpoint=_HF_HOME / "models--google--owlv2-base-patch16-ensemble",
        license="Apache-2.0",
        commercial_ok=True,
        status="candidate",  # declared; no detector backend registered yet
        input_contract="RGB image + text queries",
        output_contract="Boxes + per-query scores",
    ),
    ModelSpec(
        name="grounding_dino_tiny",
        task="open_vocabulary_detection",
        source="huggingface:IDEA-Research/grounding-dino-tiny",
        checkpoint=_HF_HOME / "models--IDEA-Research--grounding-dino-tiny",
        license="Apache-2.0",
        commercial_ok=True,
        status="candidate",  # declared; no detector backend registered yet
        input_contract="RGB image + text prompt",
        output_contract="Boxes + phrase labels + scores",
    ),
    ModelSpec(
        name="sam2_hiera_tiny",
        task="promptable_segmentation",
        source="github:facebookresearch/sam2",
        checkpoint=_TORCH_HOME / "sam2_hiera_tiny.pt",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=450.0,
        status="candidate",
        input_contract="RGB image (1024, 1024) or native",
        output_contract="Binary masks (N, H, W)",
    ),
    ModelSpec(
        name="sam2_1_hiera_small_hf",
        task="promptable_segmentation",
        source="huggingface:facebook/sam2.1-hiera-small@ee5bba1d82bb8749febdf90f45e84b687142ba03",
        checkpoint=_HF_HOME / "models--facebook--sam2.1-hiera-small",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=1670.0,  # measured: RTX 4050, fp32, 14-15 box prompts on a 1536x1024 photo (peak allocated)
        status="active",  # integrated: perception/segmentation/sam2_box_prompter.py -> grounded_scene.py -> vertical_slice perception stage
        input_contract="RGB image + detector boxes",
        output_contract="One binary instance mask per box (H, W)",
    ),
    ModelSpec(
        name="florence2_base_hf",
        task="object_detection",
        source="huggingface:florence-community/Florence-2-base@00921df66db728a9ceb750f5eca43e5c203a2051",
        checkpoint=_HF_HOME / "models--florence-community--Florence-2-base",
        license="MIT",
        commercial_ok=True,
        measured_vram_mb=631.0,  # measured: RTX 4050, fp32, <OD> on one 1536x1024 room photograph (peak allocated)
        status="active",  # opt-in second-opinion detector: perception/detection/florence2_detector.py -> vertical_slice perception_second_opinion
        input_contract="RGB image",
        output_contract="Labelled boxes without scores (the <OD> task has none)",
    ),
    ModelSpec(
        name="dinov2_small_hf",
        task="appearance_embedding",
        source="huggingface:facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056",
        checkpoint=_HF_HOME / "models--facebook--dinov2-small",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=0.0,  # not yet measured (22M parameters, one 224x224 batch per photograph)
        status="active",  # integrated: perception/instances/dinov2_hf.py -> vertical_slice perception_appearance -> association gate
        input_contract="RGB crop of an instance mask, 224x224",
        output_contract="Unit-norm 384-d CLS embedding per instance",
    ),
    ModelSpec(
        name="triposr",
        task="image_to_3d",
        source="huggingface:stabilityai/TripoSR@5b521936b01fbe1890f6f9baed0254ab6351c04a",  # engine/multiengine/image_to_3d_triposr.py
        checkpoint=_HF_HOME / "models--stabilityai--TripoSR",
        license="MIT",
        commercial_ok=True,
        measured_vram_mb=2379.0,  # RTX 4050 Laptop, one 512px cut-out, marching cubes 256
        status="candidate",
        input_contract="RGBA cut-out of one object",
        output_contract="Generated mesh with vertex colours: not measured, no metric scale",
        known_limitations="Unseen sides are invented. Code is cloned separately at a pinned commit.",
    ),
    ModelSpec(
        name="sam2_hiera_small",
        task="promptable_segmentation",
        source="github:facebookresearch/sam2",
        checkpoint=_TORCH_HOME / "sam2_hiera_small.pt",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=650.0,
        status="candidate",
        input_contract="RGB image (1024, 1024) or native",
        output_contract="Binary masks (N, H, W)",
    ),
    ModelSpec(
        name="sam2_hiera_base_plus",
        task="promptable_segmentation",
        source="github:facebookresearch/sam2",
        checkpoint=_TORCH_HOME / "sam2_hiera_base_plus.pt",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=900.0,
        status="candidate",
        input_contract="RGB image (1024, 1024) or native",
        output_contract="Binary masks (N, H, W)",
    ),
    ModelSpec(
        name="sam2_hiera_large",
        task="promptable_segmentation",
        source="github:facebookresearch/sam2",
        checkpoint=_TORCH_HOME / "sam2_hiera_large.pt",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=1750.0,
        status="candidate",
        input_contract="RGB image (1024, 1024) or native",
        output_contract="Binary masks (N, H, W)",
    ),
    ModelSpec(
        name="mast3r_vitlarge",
        task="dense_matching",
        source="github:naver/mast3r",
        checkpoint=_TORCH_HOME / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
        license="CC-BY-NC-4.0",
        commercial_ok=False,
        measured_vram_mb=1200.0,
        status="candidate",
        input_contract="Pair of RGB images (H, W, 3)",
        output_contract="Dense pointmaps (H, W, 3) and correspondences",
    ),
    ModelSpec(
        name="dinov2_vits14",
        task="visual_reid",
        source="torch.hub:facebookresearch/dinov2",
        checkpoint=_TORCH_HOME / "dinov2_vits14_pretrain.pth",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=350.0,
        status="candidate",
        input_contract="RGB image crop or masked instance (H, W, 3)",
        output_contract="Normalized embedding vector (384,)",
    ),
    ModelSpec(
        name="dinov2_vitb14",
        task="visual_reid",
        source="torch.hub:facebookresearch/dinov2",
        checkpoint=_TORCH_HOME / "dinov2_vitb14_pretrain.pth",
        license="Apache-2.0",
        commercial_ok=True,
        measured_vram_mb=700.0,
        status="candidate",
        input_contract="RGB image crop or masked instance (H, W, 3)",
        output_contract="Normalized embedding vector (768,)",
    ),
]

for m in _DEFAULT_MODELS:
    if m.name not in _REGISTRY:
        _REGISTRY[m.name] = m


ALLOWED_PRODUCTION_LICENCES: frozenset[str] = frozenset(
    {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}
)


class LicenceNotAllowedError(RuntimeError):
    """A model's licence is empty or not cleared for production use."""


def assert_production_licences(model_names: Iterable[str]) -> None:
    """Raise unless every named model has an allowed production licence.

    Unknown names raise KeyError; disallowed or empty licences raise
    LicenceNotAllowedError naming the model and its licence."""
    for name in model_names:
        spec = get(name)
        if spec is None:
            raise KeyError(name)
        if spec.license not in ALLOWED_PRODUCTION_LICENCES:
            raise LicenceNotAllowedError(
                f"model {name!r} has licence {spec.license!r}, "
                "not allowed for production"
            )


# ------------------------------------------------------------------ lifecycle: computed from evidence, never stored

LIFECYCLE = ("DISCOVERED", "EVALUATED", "APPROVED", "INTEGRATING", "INTEGRATED", "VALIDATING", "ACTIVE",
             "DEPRECATED", "BLOCKED", "FAILED", "UNAVAILABLE")

_ROOT = Path(__file__).resolve().parents[1]

#: ``<name>/{test_run,integration,inference}.json``. A record counts only when its "model" is that name and its
#: "identity" is the declared sha256 (the declared source when no hash exists), so changing a checkpoint id voids it.
#: inference.json also names an "artifact" (a repo file written by a real run) and a string it "cites" from it.
EVIDENCE_DIR = _ROOT / "benchmarks" / "model_evidence"


class Lifecycle(NamedTuple):
    state: str
    missing: str  # the evidence that would advance it (or why it is stopped); "" when ACTIVE


@cache
def _hash_cached(path: str, sha256: str, size: int, mtime_ns: int) -> bool:
    return verify_checkpoint(Path(path), sha256)


def _hash_matches(path: Path, sha256: str) -> bool:
    """`verify_checkpoint` once per file version per process. For reports only: loading uses `require_verified`."""
    try:
        st = Path(path).stat()
        return _hash_cached(str(path), sha256, st.st_size, st.st_mtime_ns)
    except OSError:  # absent, a directory, or unreadable: nothing was verified
        return False


def _weights_present(spec: ModelSpec) -> bool:
    """A file, or for Hugging Face a downloaded snapshot (of the pinned revision): a failed download leaves none."""
    p = spec.checkpoint
    if p is None:
        return False
    if spec.source.startswith("huggingface:"):
        revision = spec.source.partition("@")[2] or "*"
        return any(f.is_file() for f in Path(p).glob(f"snapshots/{revision}/*"))
    return Path(p).is_file()


def _record(path: Path, name: str, identity: str) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) and d.get("model") == name and d.get("identity") == identity else {}


def _cites_real_artifact(record: dict) -> bool:
    artifact, cites = record.get("artifact"), record.get("cites")
    if not artifact or not cites:
        return False
    path = (_ROOT / artifact).resolve()
    if not path.is_relative_to(_ROOT) or not path.is_file():
        return False
    return cites in path.read_text(encoding="utf-8", errors="ignore")


def lifecycle(name: str, records_dir: Path | None = None) -> Lifecycle:
    """The state the evidence for `name` (a registry name, or its checkpoint's file stem) supports. ACTIVE needs a
    recorded inference AND the weights on this machine. Never loads a model or touches the network."""
    spec = get(name) or next((s for s in _REGISTRY.values() if s.checkpoint and s.checkpoint.stem == name), None)
    if spec is None:
        return Lifecycle("DISCOVERED", "not declared in perception/model_registry.py")
    if spec.status == "deprecated":
        return Lifecycle("DEPRECATED", "declared deprecated")
    if spec.license.strip().lower() in ("", "undeclared", "unknown"):
        return Lifecycle("DISCOVERED", "no recorded weights licence")
    if spec.license not in ALLOWED_PRODUCTION_LICENCES:
        return Lifecycle("BLOCKED", f"licence {spec.license!r} is not allowed in production")
    base, identity = (records_dir or EVIDENCE_DIR) / spec.name, spec.sha256 or spec.source

    def rec(kind: str) -> dict:
        return _record(base / f"{kind}.json", spec.name, identity)

    present = _weights_present(spec)
    if present and spec.checkpoint and spec.sha256 and not _hash_matches(spec.checkpoint, spec.sha256):
        return Lifecycle("FAILED", "weights file does not match its sha256")
    for kind in ("test_run", "integration", "inference"):
        if rec(kind).get("passed") is False:
            return Lifecycle("FAILED", f"{kind}.json records a failure")
    if _cites_real_artifact(rec("inference")):
        if not present:
            return Lifecycle("UNAVAILABLE", "inference recorded, but the weights are not on this machine")
        return Lifecycle("ACTIVE", "")
    if rec("integration").get("passed") is True:
        if rec("test_run").get("passed") is True:
            return Lifecycle("VALIDATING", "no recorded real inference (inference.json)")
        return Lifecycle("INTEGRATED", "no passing test_run.json")
    if present:
        return Lifecycle("INTEGRATING", "no passing integration.json")
    if spec.status == "active":
        return Lifecycle("APPROVED", "weights not on this machine")
    return Lifecycle("EVALUATED", "a candidate: not selected for the production path")


_REGISTRY["upernet_convnext_tiny"] = ModelSpec(
    name="upernet_convnext_tiny",
    task="semantic_segmentation",
    source="huggingface:openmmlab/upernet-convnext-tiny",
    checkpoint=_HF_HOME / "models--openmmlab--upernet-convnext-tiny",
    license="MIT",
    architecture="UperNet ConvNeXt-Tiny (ADE20K)",
    known_limitations="surface masks for the single-image layout stage",
)

#: name -> (VRAM MB, system RAM MB, download MB). Conservative planning estimates, not benchmarks of this machine.
_NEEDS: dict[str, tuple[int, int, int]] = {
    "midas_dpt_hybrid": (1200, 4000, 493), "midas_small": (350, 2000, 86), "maskrcnn_resnet50_fpn": (900, 4000, 178),
    "sam_vit_h": (5600, 8000, 2565), "sam_vit_b": (3000, 4000, 375), "lightglue_aliked": (450, 2000, 3),
    "dedode": (1000, 4000, 58), "xfeat": (350, 2000, 6), "heuristic_depth_prior": (0, 512, 0),
    "depth_anything_v2": (1100, 4000, 99), "depth_anything_v2_metric_indoor": (1100, 4000, 99),
    "owlvit_base_patch32": (1500, 4000, 613), "owlv2_base_patch16": (3000, 6000, 620),
    "grounding_dino_tiny": (2500, 6000, 691), "sam2_hiera_tiny": (450, 4000, 156), "sam2_hiera_small": (650, 4000, 184),
    "sam2_hiera_base_plus": (900, 4000, 323), "sam2_hiera_large": (1750, 6000, 898),
    "sam2_1_hiera_small_hf": (1670, 4000, 184), "florence2_base_hf": (1000, 4000, 466),
    "triposr": (3000, 8000, 1600),
    "dinov2_small_hf": (500, 2000, 88), "mast3r_vitlarge": (4000, 8000, 2755), "dinov2_vits14": (350, 2000, 88),
    "dinov2_vitb14": (700, 4000, 346), "upernet_convnext_tiny": (1000, 4000, 240),
}
for _name, (_vram, _ram, _size) in _NEEDS.items():
    _REGISTRY[_name] = replace(_REGISTRY[_name], vram_need_mb=_vram, ram_need_mb=_ram, size_mb=_size)

#: the declarations as written here; record_pretrained() overwrites _REGISTRY entries at load time, gating must not move
DECLARED: dict[str, ModelSpec] = dict(_REGISTRY)
