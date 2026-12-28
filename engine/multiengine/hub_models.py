"""Hugging Face / torchvision models run through one adapter per task.

A model's status is what has been observed, never what is declared: ``registered`` (listed here), ``downloaded``
(pinned weights on this machine), ``loads``, ``runs`` (inference on real photographs passed the task's sanity check).
``runs`` is NOT an accuracy claim and not pipeline integration: there is no ground truth for these outputs.

    python -m engine.multiengine.hub_models list
    python -m engine.multiengine.hub_models download [KEY ...]
    python -m engine.multiengine.hub_models smoke [KEY ...]     # writes benchmarks/hub_models/evidence.json

Models whose weights are not cleared for commercial use run only with REALITY_DEV_MODE=1.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import textwrap
import time
import types
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from engine.hardware.model_gate import ModelNotAllowed, dev_mode

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "benchmarks" / "hub_models" / "evidence.json"
PHOTOS = ROOT / "datasets" / "south_building" / "images"
_LABELS = ["building", "window", "door", "tree", "roof", "car"]


@dataclass(frozen=True)
class HubModel:
    key: str
    name: str  # as it appears in the master engine list
    task: str
    repo: str  # Hugging Face repo, or "torchvision:<builder>"
    revision: str
    licence: str | None  # the model card's licence tag; None = the card has none
    commercial: bool | None  # None = not established
    note: str = ""


def _m(key, name, task, repo, revision, licence, commercial, note=""):
    return HubModel(key, name, task, repo, revision, licence, commercial, note)


_NC = "non-commercial weights"
_OTHER = "card says 'other': commercial terms not established"
MODELS: tuple[HubModel, ...] = (
    _m("depth_anything_v2_small", "Depth Anything V2", "depth", "depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f365", "apache-2.0", True),
    _m("depth_anything_v2_base", "Depth Anything V2", "depth", "depth-anything/Depth-Anything-V2-Base-hf", "b1958afc87fb", "cc-by-nc-4.0", False, _NC),
    _m("depth_anything_v2_large", "Depth Anything V2", "depth", "depth-anything/Depth-Anything-V2-Large-hf", "7581137eff8d", "cc-by-nc-4.0", False, _NC),
    _m("depth_anything_v2_metric_indoor", "Depth Anything V2", "depth", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", "8078d68a9c75", None, None),
    _m("depth_anything_v2_metric_outdoor", "Depth Anything V2", "depth", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", "fd2c22027eaf", None, None),
    _m("depth_anything_v1_small", "Depth Anything", "depth", "LiheYoung/depth-anything-small-hf", "25216a913fa2", "apache-2.0", True),
    _m("depth_pro", "Depth Pro", "depth", "apple/DepthPro-hf", "de816c8ce716", "apple-amlr", False, _NC),
    _m("zoedepth", "ZoeDepth", "depth", "Intel/zoedepth-nyu-kitti", "f364d4c7936e", "mit", True),
    _m("dpt_large", "MiDaS DPT", "depth", "Intel/dpt-large", "bc15f29aa3a8", "apache-2.0", True),
    _m("dpt_hybrid", "MiDaS DPT", "depth", "Intel/dpt-hybrid-midas", "11eaf7a1cf4b", "apache-2.0", True),
    _m("mask2former_ade", "Mask2Former", "semantic", "facebook/mask2former-swin-small-ade-semantic", "717a6bb84e96", "other", None, _OTHER),
    _m("mask2former_coco", "Mask2Former", "instance", "facebook/mask2former-swin-tiny-coco-instance", "22c4a2f15dc8", "other", None, _OTHER),
    _m("oneformer_ade", "OneFormer", "oneformer", "shi-labs/oneformer_ade20k_swin_tiny", "05f2812b1ecc", "mit", True),
    _m("segformer_ade", "SegFormer", "semantic", "nvidia/segformer-b2-finetuned-ade-512-512", "de01bae28967", "other", False, "NVIDIA licence: non-commercial"),
    _m("sam_vit_base", "SAM", "masks", "facebook/sam-vit-base", "70c1a07f894e", "apache-2.0", True),
    _m("sam2_tiny", "SAM 2", "masks", "facebook/sam2.1-hiera-tiny", "de431c404385", "apache-2.0", True),
    _m("sam2_small", "SAM 2", "masks", "facebook/sam2.1-hiera-small", "ee5bba1d82bb", "apache-2.0", True),
    _m("sam2_large", "SAM 2", "masks", "facebook/sam2.1-hiera-large", "665f8e2ad61c", "apache-2.0", True),
    _m("grounding_dino_tiny", "Grounding DINO", "text_detection", "IDEA-Research/grounding-dino-tiny", "a2bb814dd30d", "apache-2.0", True),
    _m("grounding_dino_base", "Grounding DINO", "text_detection", "IDEA-Research/grounding-dino-base", "12bdfa3120f3", "apache-2.0", True),
    _m("owlvit", "OWL-ViT", "text_detection", "google/owlvit-base-patch32", "cbc355fb3645", "apache-2.0", True),
    _m("owlv2", "OWLv2", "text_detection", "google/owlv2-base-patch16-ensemble", "cfd3195ba4ea", "apache-2.0", True),
    _m("deformable_detr", "Deformable DETR", "detection", "SenseTime/deformable-detr", "83ecd2694519", "apache-2.0", True),
    _m("rtdetr", "RT-DETR", "detection", "PekingU/rtdetr_r50vd", "df939e661d8c", "apache-2.0", True),
    _m("dinov2_small", "DINOv2", "embedding", "facebook/dinov2-small", "ed25f3a31f01", "apache-2.0", True),
    _m("dinov2_base", "DINOv2", "embedding", "facebook/dinov2-base", "f9e44c814b77", "apache-2.0", True),
    _m("siglip2", "SigLIP 2", "embedding", "google/siglip2-base-patch16-224", "75de2d55ec2d", "apache-2.0", True),
    _m("clip", "CLIP", "embedding", "openai/clip-vit-base-patch32", "3d74acf9a28c", None, None),
    _m("florence2", "Florence-2", "caption", "florence-community/Florence-2-base", "00921df66db7", "mit", True),
    _m("superpoint", "SuperPoint", "keypoints", "magic-leap-community/superpoint", "734450e9ffe2", "other", False, "Magic Leap licence: non-commercial"),
    _m("superglue", "SuperGlue", "matching", "magic-leap-community/superglue_indoor", "413dc1d8a2b0", "other", False, "Magic Leap licence: non-commercial"),
    _m("lightglue_superpoint", "LightGlue", "matching", "ETH-CVG/lightglue_superpoint", "5f5f626efee9", "other", False, "uses SuperPoint weights (non-commercial)"),
    _m("lightglue_disk", "LightGlue", "matching", "ETH-CVG/lightglue_disk", "2df49cd2b07e", "apache-2.0", True),
    _m("efficientloftr", "EfficientLoFTR", "matching", "zju-community/efficientloftr", "face1a79050f", "apache-2.0", True),
    _m("raft_small", "RAFT", "flow", "torchvision:raft_small", "C_T_V2", "BSD-3-Clause", None, "weights trained on research datasets"),
    _m("raft_large", "RAFT", "flow", "torchvision:raft_large", "C_T_SKHT_V2", "BSD-3-Clause", None, "weights trained on research datasets"),
)
BY_KEY = {m.key: m for m in MODELS}


def _spec(key: str) -> HubModel:
    if key not in BY_KEY:
        raise KeyError(f"unknown model {key!r}; see: python -m engine.multiengine.hub_models list")
    return BY_KEY[key]


def download(key: str) -> None:
    """Fetch the pinned weights from the official source."""
    m = _spec(key)
    if m.repo.startswith("torchvision:"):
        _raft_weights(m).get_state_dict(progress=False)
        return
    from huggingface_hub import HfApi, snapshot_download

    files = HfApi().list_repo_files(m.repo, revision=m.revision)
    skip = ["*.h5", "*.msgpack", "*.onnx", "onnx/*", "*.tflite", "coreml/*"]
    if any(f.endswith(".safetensors") for f in files):
        skip += ["*.bin", "*.pt", "*.pth"]
    snapshot_download(m.repo, revision=m.revision, ignore_patterns=skip)


def _raft_weights(m: HubModel):
    from torchvision.models import optical_flow

    name = "Raft_Small_Weights" if m.repo.endswith("small") else "Raft_Large_Weights"
    return getattr(optical_flow, name)[m.revision]


def _local(m: HubModel) -> str:
    # the snapshot folder itself: newer huggingface_hub calls a filtered download "incomplete" and refuses it
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(HF_HUB_CACHE) / f"models--{m.repo.replace('/', '--')}" / "snapshots"
    path = next(root.glob(f"{m.revision}*"), None)  # revisions are pinned by a commit prefix
    if path is None:
        raise FileNotFoundError(root / m.revision)
    return str(path)


def downloaded(key: str) -> bool:
    m = _spec(key)
    if m.repo.startswith("torchvision:"):
        import torch

        return (Path(torch.hub.get_dir()) / "checkpoints" / _raft_weights(m).url.rsplit("/", 1)[1]).is_file()
    try:
        path = Path(_local(m))
    except Exception:  # noqa: BLE001 -- any failure to resolve the pinned snapshot means "not here"
        return False
    return any(f.suffix in (".safetensors", ".bin", ".pt", ".pth") and f.is_file() for f in path.rglob("*"))


# transformers 5.23.0 bugs that left EfficientLoFTR on its coarse 8 px grid: method -> (wrong line, right line)
_LOFTR_FIXES = {
    # match slot j holds image0 index i, so its image1 index is j itself, not the match of image0 pixel j
    "_get_matches_from_scores": (
        ("matching_indices = torch.cat([max_indices_0, max_indices_1]).reshape(batch_size, 2, -1)",
         "matching_scores_1 = matching_scores_0\n"
         "    matching_indices = torch.stack([max_indices_0, torch.arange(height1 * width1, device=scores.device)"
         ".expand(batch_size, -1)], dim=1)"),
    ),
    # dual softmax over the two windows; dim 1 is the match list once there is a batch dimension
    "_fine_matching": (
        ("nn.functional.softmax(fine_confidence, 1) * nn.functional.softmax(fine_confidence, 2)",
         "nn.functional.softmax(fine_confidence, -2) * nn.functional.softmax(fine_confidence, -1)"),
    ),
    # gathered along the match list instead of the window grid, so both offsets were always the first cell
    "_get_first_stage_fine_matching": (
        ("torch.gather(grid, 1, indices_0", "torch.gather(grid, 2, indices_0"),
        ("torch.gather(grid, 1, indices_1", "torch.gather(grid, 2, indices_1"),
    ),
}


def _fix_efficientloftr(model: Any) -> None:
    """Patch this instance only. ponytail: edits library source text and fails loudly if it changes; drop once upstream is fixed."""
    namespace = dict(vars(sys.modules[type(model).__module__]))
    for name, edits in _LOFTR_FIXES.items():
        source = textwrap.dedent(inspect.getsource(getattr(type(model), name)))
        for wrong, right in edits:
            if wrong not in source:
                raise RuntimeError(f"EfficientLoFTR {name} no longer matches the patched transformers source; recheck the fix")
            source = source.replace(wrong, right)
        exec(source, namespace)  # noqa: S102 -- the installed library's own source plus the constants above
        setattr(model, name, types.MethodType(namespace[name], model))


def load(key: str, device: str | None = None) -> tuple[Any, Any, str]:
    """(model, processor, device) for a downloaded model; refuses weights not cleared outside developer mode."""
    m = _spec(key)
    if m.commercial is not True and not dev_mode():
        raise ModelNotAllowed(f"{key}: {m.note or 'licence not established'}; set REALITY_DEV_MODE=1 to evaluate it")
    import torch
    import transformers as tf

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if m.task == "flow":
        from torchvision.models import optical_flow

        weights = _raft_weights(m)
        builder = getattr(optical_flow, m.repo.split(":")[1])
        return builder(weights=weights, progress=False).to(device).eval(), weights.transforms(), device
    if key == "lightglue_disk":
        from engine.multiengine import disk_lightglue

        disk, matcher, device = disk_lightglue.load(device)
        return disk, matcher, device
    path = _local(m)
    sam2 = "sam2" in m.repo
    model_class, processor_class = {
        "depth": ("AutoModelForDepthEstimation", "AutoImageProcessor"),
        "semantic": ("AutoModelForUniversalSegmentation" if "mask2former" in m.repo else "AutoModelForSemanticSegmentation", "AutoImageProcessor"),
        "instance": ("AutoModelForUniversalSegmentation", "AutoImageProcessor"),
        "oneformer": ("AutoModelForUniversalSegmentation", "AutoProcessor"),
        "masks": ("Sam2Model" if sam2 else "SamModel", "Sam2Processor" if sam2 else "SamProcessor"),
        "text_detection": ("AutoModelForZeroShotObjectDetection", "AutoProcessor"),
        "detection": ("AutoModelForObjectDetection", "AutoImageProcessor"),
        "embedding": ("AutoModel", "AutoImageProcessor"),
        "caption": ("AutoModelForImageTextToText", "AutoProcessor"),
        "keypoints": ("AutoModelForKeypointDetection", "AutoImageProcessor"),
        "matching": ("AutoModelForKeypointMatching", "AutoImageProcessor"),
    }[m.task]
    processor = getattr(tf, processor_class).from_pretrained(path, local_files_only=True)
    model = getattr(tf, model_class).from_pretrained(path, local_files_only=True).to(device).eval()
    if key == "efficientloftr":
        _fix_efficientloftr(model)
    return model, processor, device


def infer(key: str, loaded: tuple[Any, Any, str], images: list[Image.Image], labels: list[str] | None = None) -> dict:
    """Run one model. ``images`` holds one photo, or two overlapping ones for matching and flow."""
    import torch

    m = _spec(key)
    model, processor, device = loaded
    image = images[0].convert("RGB")
    size = [(image.height, image.width)]
    labels = labels or _LABELS
    with torch.no_grad():
        if m.task == "flow":
            a, b = (torch.from_numpy(np.array(i.convert("RGB").resize((520, 360)))).permute(2, 0, 1)[None] for i in images[:2])
            a, b = processor(a, b)
            return {"flow": model(a.to(device), b.to(device))[-1][0].cpu().numpy()}
        if m.key == "lightglue_disk":
            from engine.multiengine import disk_lightglue

            return disk_lightglue.infer_pair(loaded, images[0], images[1])
        if m.task == "matching":
            pair = [i.convert("RGB") for i in images[:2]]
            inputs = processor([pair], return_tensors="pt").to(device)
            out = model(**inputs)
            found = processor.post_process_keypoint_matching(out, [[(i.height, i.width) for i in pair]], threshold=0.2)[0]
            return {"keypoints0": found["keypoints0"].cpu().numpy(), "keypoints1": found["keypoints1"].cpu().numpy(),
                    "scores": found["matching_scores"].cpu().numpy()}
        if m.task == "keypoints":
            inputs = processor(images=image, return_tensors="pt").to(device)
            found = processor.post_process_keypoint_detection(model(**inputs), size)[0]
            return {"keypoints": found["keypoints"].cpu().numpy()}
        if m.task == "masks":
            centre = [image.width / 2, image.height / 2]
            if "sam2" in m.repo:
                inputs = processor(images=image, input_points=[[[centre]]], return_tensors="pt").to(device)
                masks = processor.post_process_masks(model(**inputs).pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
            else:
                inputs = processor(images=image, input_points=[[centre]], return_tensors="pt").to(device)
                masks = processor.image_processor.post_process_masks(
                    model(**inputs).pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
            return {"masks": masks[0].numpy()}
        if m.task == "text_detection":
            if "grounding-dino" in m.repo:
                inputs = processor(images=image, text=". ".join(labels) + ".", return_tensors="pt").to(device)
                found = processor.post_process_grounded_object_detection(
                    model(**inputs), inputs["input_ids"], threshold=0.25, text_threshold=0.25, target_sizes=size)[0]
            else:
                inputs = processor(text=[labels], images=image, return_tensors="pt").to(device)
                found = processor.post_process_grounded_object_detection(
                    model(**inputs), threshold=0.1, target_sizes=size, text_labels=[labels])[0]
            return {"boxes": found["boxes"].cpu().numpy(), "scores": found["scores"].cpu().numpy(),
                    "labels": list(found["text_labels"])}
        if m.task == "caption":
            inputs = processor(text="<CAPTION>", images=image, return_tensors="pt").to(device)
            ids = model.generate(**inputs, max_new_tokens=64, num_beams=3)
            return {"text": processor.batch_decode(ids, skip_special_tokens=True)[0].strip()}
        kwargs = {"task_inputs": ["semantic"]} if m.task == "oneformer" else {}
        inputs = processor(images=image, return_tensors="pt", **kwargs).to(device)
        if m.task == "embedding":
            if hasattr(model, "get_image_features"):
                out = model.get_image_features(**inputs)
                vector = out if isinstance(out, torch.Tensor) else out.pooler_output
            else:
                vector = model(**inputs).last_hidden_state[:, 0]
            return {"embedding": vector[0].cpu().numpy()}
        out = model(**inputs)
        if m.task == "depth":
            sizes = {"source_sizes": size} if "zoedepth" in m.repo else {}
            depth = processor.post_process_depth_estimation(out, target_sizes=size, **sizes)[0]["predicted_depth"]
            return {"depth": depth.cpu().numpy()}
        if m.task == "detection":
            found = processor.post_process_object_detection(out, threshold=0.3, target_sizes=size)[0]
            return {"boxes": found["boxes"].cpu().numpy(), "scores": found["scores"].cpu().numpy(),
                    "labels": [model.config.id2label[int(i)] for i in found["labels"]]}
        if m.task == "instance":
            found = processor.post_process_instance_segmentation(out, target_sizes=size, threshold=0.5)[0]
            return {"segmentation": found["segmentation"].cpu().numpy(),
                    "labels": [model.config.id2label[s["label_id"]] for s in found["segments_info"]]}
        seg = processor.post_process_semantic_segmentation(out, target_sizes=size)[0].cpu().numpy()
        return {"segmentation": seg, "labels": [model.config.id2label[int(i)] for i in np.unique(seg)]}


def sanity(task: str, out: dict) -> tuple[bool, str]:
    """Is this a usable output at all? Returns (passed, what was seen)."""
    if task == "depth":
        d = out["depth"]
        ok = bool(np.isfinite(d).all() and d.std() > 1e-3)
        return ok, f"depth {d.shape}, range {d.min():.2f} to {d.max():.2f}"
    if task in ("semantic", "instance", "oneformer"):
        return len(out["labels"]) >= 1, f"{len(out['labels'])} regions: {', '.join(sorted(set(out['labels']))[:6])}"
    if task == "masks":
        areas = [float(x.mean()) for x in out["masks"]]
        return any(0 < a < 1 for a in areas), f"mask areas {[round(a, 3) for a in areas]}"
    if task in ("detection", "text_detection"):
        return len(out["boxes"]) >= 1, f"{len(out['boxes'])} boxes: {', '.join(sorted(set(map(str, out['labels'])))[:6])}"
    if task == "embedding":
        v = out["embedding"]
        return bool(np.isfinite(v).all() and np.linalg.norm(v) > 0), f"{v.shape[0]}-d vector"
    if task == "caption":
        return len(out["text"].split()) >= 3, out["text"][:120]
    if task == "keypoints":
        return len(out["keypoints"]) >= 50, f"{len(out['keypoints'])} keypoints"
    if task == "matching":
        return len(out["scores"]) >= 20, f"{len(out['scores'])} matches"
    f = out["flow"]
    return bool(np.isfinite(f).all() and np.abs(f).mean() > 0.1), f"mean motion {np.abs(f).mean():.1f} px"


def smoke(key: str) -> dict:
    """Load and run one downloaded model on real photographs; the record says how far it got."""
    import torch

    m = _spec(key)
    record: dict[str, Any] = {"status": "registered", "detail": "", "measured_at": datetime.now(timezone.utc).isoformat()}
    if not downloaded(key):
        record["detail"] = "weights not downloaded"
        return record
    record["status"] = "downloaded"
    images = [Image.open(p).convert("RGB") for p in sorted(PHOTOS.glob("*.[Jj][Pp][Gg]"))[:2]]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    loaded = None
    try:
        start = time.perf_counter()
        loaded = load(key)
        record.update(status="loads", load_seconds=round(time.perf_counter() - start, 1), device=loaded[2])
        start = time.perf_counter()
        passed, seen = sanity(m.task, infer(key, loaded, images))
        record.update(status="runs" if passed else "loads", detail=seen, infer_seconds=round(time.perf_counter() - start, 2))
        if torch.cuda.is_available():
            record["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    except Exception as exc:  # noqa: BLE001 -- the failure IS the result being recorded
        record["detail"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        loaded = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return record


def _evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {}


def status() -> list[dict]:
    """Every model with the furthest state recorded for it (``registered`` when never run)."""
    seen = _evidence()
    return [{**asdict(m), "status": "registered", **seen.get(m.key, {})} for m in MODELS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=["list", "download", "smoke"])
    ap.add_argument("keys", nargs="*", help="model keys; default: all")
    args = ap.parse_args(argv)
    keys = args.keys or [m.key for m in MODELS]
    failed = 0
    for key in keys:
        if args.action == "list":
            row = next(r for r in status() if r["key"] == key)
            print(f"{key:34} {row['task']:15} {row['status']:11} {row['licence'] or 'no licence tag'}")
        elif args.action == "download":
            try:
                download(key)
                print(f"downloaded {key}", flush=True)
            except Exception as exc:  # noqa: BLE001 -- one failure must not stop the rest
                failed += 1
                print(f"FAILED {key}: {type(exc).__name__}: {exc}", flush=True)
        else:
            if not downloaded(key):   # keep what an earlier run recorded
                failed += 1
                print(f"{key:34} weights not downloaded", flush=True)
                continue
            record = smoke(key)
            EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
            EVIDENCE.write_text(json.dumps({**_evidence(), key: record}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            failed += record["status"] != "runs"
            print(f"{key:34} {record['status']:11} {record['detail']}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
