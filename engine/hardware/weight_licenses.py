"""Licence metadata for model WEIGHTS, kept apart from the software licence on ``EngineSpec.licence``.

Code and checkpoints are licensed separately: VGGT's code is commercial-friendly while its original ``VGGT-1B`` checkpoint
is CC-BY-NC-4.0. An engine is judged on what it would actually load, so each engine lists the weight *options* it can run
with (any one is enough). ``commercial_ok`` is tri-state: True/False only where a model card or README said so (``source`` +
``checked_on`` record where and when); None = not established, never guessed. ``()`` = the engine loads no learned weights.

This table is the preflight's own, deliberately small: it does not depend on the multi-engine registry schema.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WeightOption:
    name: str
    kind: str  # "hf" (Hugging Face hub cache repo id) | "file" (path relative to the weights root or torch-hub checkpoints dir)
    locator: str
    licence: str | None = None  # licence of THESE weights; None = not established
    commercial_ok: bool | None = None
    source: str = ""  # where the licence was read
    checked_on: str = ""  # ISO date it was read; "" when unverified
    note: str = ""


CHECKED = "2026-12-16"
_HF = "https://huggingface.co/"


def _hf(repo: str, licence: str | None, ok: bool | None, note: str = "") -> WeightOption:
    src, on = (f"{_HF}{repo} (model card)", CHECKED) if licence else ("", "")
    return WeightOption(repo, "hf", repo, licence, ok, src, on, note)


# engine_id -> weight options (any one suffices). Missing key = weights licence never recorded (reported as unverified).
WEIGHT_MANIFEST: dict[str, tuple[WeightOption, ...]] = {
    "colmap": (),
    "open3d_tsdf": (),
    "tracking": (),  # OpenCV geometric tracking: no learned weights
    "depth_anything": (_hf("depth-anything/Depth-Anything-V2-Small-hf", "Apache-2.0", True),),
    "depth_anything_v3": (_hf("depth-anything/Depth-Anything-V3-Small-hf", None, None,
                              "HF API returned 401 for this id on 2026-12-16: repo may not exist; licence unreadable"),),
    "dinov2": (_hf("facebook/dinov2-base", "Apache-2.0", True),),
    "grounding_dino": (_hf("IDEA-Research/grounding-dino-tiny", "Apache-2.0", True),),
    "florence2": (_hf("florence-community/Florence-2-base", "MIT", True), _hf("microsoft/Florence-2-base", "MIT", True)),
    "owlvit": (_hf("google/owlvit-base-patch32", "Apache-2.0", True),),
    "sam2": (_hf("facebook/sam2.1-hiera-small", "Apache-2.0", True),),
    "sam": (WeightOption("SAM ViT-B", "file", "sam_vit_b_01ec64.pth", note="repo code is Apache-2.0; checkpoint licence not read"),),
    "sam3": (WeightOption("SAM 3", "hf", "facebook/sam3", "other (SAM licence, gated)", None, f"{_HF}facebook/sam3 (model card)",
                          CHECKED, "licence is 'other' and manually gated: commercial terms not established"),),
    "midas": (WeightOption("MiDaS DPT_Hybrid", "file", "dpt_hybrid_384.pt", note="repo code is MIT; checkpoint licence not read"),),
    "mask_rcnn": (WeightOption("torchvision Mask R-CNN COCO", "file", "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth",
                               note="torchvision states pretrained weights may carry their own dataset licences"),),
    "mapanything": (WeightOption("MapAnything", "hf", "facebook/MapAnything", note="HF API 401: licence unreadable"),),
    # Same project, two checkpoints: the original is non-commercial, the *Commercial* one (gated, application form) is not.
    "vggt": (
        WeightOption("VGGT-1B (original)", "hf", "facebook/VGGT-1B", "CC-BY-NC-4.0", False, f"{_HF}facebook/VGGT-1B (model card)", CHECKED,
                     "original checkpoint stays non-commercial although the code licence permits commercial use"),
        WeightOption("VGGT-1B-Commercial", "hf", "facebook/VGGT-1B-Commercial", "Meta commercial checkpoint licence (gated)", True,
                     "https://github.com/facebookresearch/vggt (README, 2025-07-29 note)", CHECKED,
                     "commercial use excluding military; access needs an application form"),
    ),
    "vggt_omega": (WeightOption("vggt_omega.pt", "file", "checkpoints/vggt_omega.pt", note="licence of this checkpoint not read"),),
    "dust3r": (WeightOption("DUSt3R ViT-L 512", "hf", "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt", "CC-BY-NC-SA-4.0", False,
                            "https://github.com/naver/dust3r (README, License)", CHECKED),),
    "mast3r": (WeightOption("MASt3R ViT-L 512 metric", "hf", "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
                            note="licence not read; same project family as DUSt3R (CC-BY-NC-SA-4.0 code)"),),
}
