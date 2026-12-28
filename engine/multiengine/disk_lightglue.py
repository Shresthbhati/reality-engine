"""Real DISK + LightGlue inference from the pinned Apache-2.0 ETH-CVG/lightglue_disk checkpoint.

``transformers`` 5.23.0 removed the remote-code ``disk`` subconfig that this checkpoint needs
(the model card states support up to v5.4.0). Rather than downgrade the shared ``.venv``, this
module loads the 26 DISK U-Net tensors into ``kornia.feature.DISK`` and the 307 LightGlue
matcher tensors into ``transformers.LightGlueForKeypointMatching`` with ``strict=True`` on both.
A single missing or renamed weight raises; there is no partial or substitute loading.

Source: https://huggingface.co/ETH-CVG/lightglue_disk, revision 2df49cd2b07e (Apache-2.0).
Related paper: LightGlue (ICCV 2023, arXiv:2306.13643), DISK (CVPR 2020, arXiv:2004.00889).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from engine.multiengine.contract import Availability, AvailabilityStatus

REPO = "ETH-CVG/lightglue_disk"
REVISION = "2df49cd2b07eda0b72cf62a56ece8b5cf0fff02e"
LICENCE = "apache-2.0"
COMMERCIAL_OK = True
# The checkpoint's own LightGlue config; the matcher threshold is fixed before scoring.
MATCH_THRESHOLD = 0.2
NMS_WINDOW = 5  # keypoint_detector_config.nms_window_size in the pinned checkpoint


def checkpoint_path() -> Path:
    """Resolve the pinned local snapshot; never downloads or falls back to another revision."""
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(HF_HUB_CACHE) / f"models--{REPO.replace('/', '--')}" / "snapshots"
    if not root.is_dir():
        raise FileNotFoundError(f"no cached HF snapshot directory for {REPO}: {root}")
    matches = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(REVISION[:12]))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one pinned snapshot {REVISION[:12]}* in {root}, found {len(matches)}")
    ckpt = matches[0] / "model.safetensors"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    return ckpt


def checkpoint_sha256() -> str:
    return hashlib.sha256(checkpoint_path().read_bytes()).hexdigest()


def probe() -> Availability:
    """Check real dependencies and the pinned weight file; hash it so provenance is verifiable."""
    import importlib.util

    missing = [p for p in ("torch", "kornia", "transformers", "safetensors", "huggingface_hub")
               if importlib.util.find_spec(p) is None]
    if missing:
        return Availability(AvailabilityStatus.BLOCKED, f"missing packages: {', '.join(missing)}",
                            "install the missing packages in the canonical .venv")
    try:
        path = checkpoint_path()
        digest = checkpoint_sha256()
    except Exception as exc:  # noqa: BLE001 -- report the exact reason weights are unavailable
        return Availability(AvailabilityStatus.BLOCKED, f"{type(exc).__name__}: {exc}",
                            f"download {REPO} at pinned revision {REVISION}")
    return Availability(
        AvailabilityStatus.AVAILABLE,
        f"DISK + LightGlue strict weights from {REPO}@{REVISION[:12]}",
        evidence=(
            f"checkpoint={path}",
            f"sha256={digest}",
            "kornia.feature.DISK and transformers.LightGlueForKeypointMatching importable",
        ),
    )


def load(device: str = "cuda") -> tuple[Any, Any, str]:
    """Return ``(disk, matcher, device)`` with every weight loaded strictly."""
    import kornia
    import torch
    from safetensors.torch import load_file
    from transformers import LightGlueConfig, LightGlueForKeypointMatching, SuperPointConfig

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = checkpoint_path()
    cfg = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    detector_cfg = cfg["keypoint_detector_config"]
    if detector_cfg["nms_window_size"] != NMS_WINDOW:
        raise RuntimeError(f"pinned checkpoint NMS window changed: {detector_cfg['nms_window_size']} != {NMS_WINDOW}")
    cfg.pop("architectures", None)
    # v5.23 requires a keypoint_detector_config to construct the wrapper; our DISK detector replaces it
    # after construction so its SuperPoint weights are neither used nor silently initialised.
    cfg["keypoint_detector_config"] = SuperPointConfig()
    lightglue_cfg = LightGlueConfig(**cfg)
    lightglue_cfg.keypoint_detector_config.descriptor_decoder_dim = detector_cfg["descriptor_decoder_dim"]

    weights = load_file(str(path), device="cpu")
    disk = kornia.feature.DISK(desc_dim=detector_cfg["descriptor_decoder_dim"]).eval()
    disk_state = {k[len("keypoint_detector.model."):]: v
                  for k, v in weights.items() if k.startswith("keypoint_detector.model.")}
    disk.load_state_dict(disk_state, strict=True)  # 26/26 tensors

    matcher = LightGlueForKeypointMatching(lightglue_cfg).eval()
    matcher.keypoint_detector = torch.nn.Identity()
    matcher_state = {k: v for k, v in weights.items() if not k.startswith("keypoint_detector.")}
    matcher.load_state_dict(matcher_state, strict=True)  # 307/307 tensors

    return disk.to(device).eval(), matcher.to(device).eval(), device


def infer_pair(
    loaded: tuple[Any, Any, str],
    image0: Any,
    image1: Any,
    *,
    max_keypoints: int = 2048,
    threshold: float = MATCH_THRESHOLD,
) -> dict[str, Any]:
    """Run DISK detection on both images and LightGlue matching on the pair.

    ``image0``/``image1`` are PIL RGB images. Returns keypoints, matching scores, and detector counts
    in each image's original pixel coordinate frame.
    """
    import numpy as np
    import torch
    from PIL import Image

    disk, matcher, device = loaded
    images = [
        torch.from_numpy(np.array(Image.Image.convert(im, "RGB"))).permute(2, 0, 1)[None].float().to(device) / 255.0
        for im in (image0, image1)
    ]
    with torch.no_grad():
        feats = [disk(im, n=max_keypoints, window_size=NMS_WINDOW, score_threshold=0.0,
                      pad_if_not_divisible=True)[0] for im in images]
        kp0, kp1 = (f.keypoints for f in feats)
        d0, d1 = (f.descriptors for f in feats)
        n = max(len(kp0), len(kp1))
        if n == 0:
            return {"keypoints0": np.zeros((0, 2)), "keypoints1": np.zeros((0, 2)),
                    "scores": np.zeros((0,)), "num_keypoints0": 0, "num_keypoints1": 0}

        def pad(t: torch.Tensor) -> torch.Tensor:
            return t[None] if len(t) == n else torch.nn.functional.pad(t[None], (0, 0, 0, n - len(t)))

        kps = torch.cat([pad(kp0), pad(kp1)], 0)[None]
        desc = torch.cat([pad(d0), pad(d1)], 0)[None]
        mask = torch.zeros(1, 2, n, dtype=torch.bool, device=device)
        mask[0, 0, :len(kp0)] = True
        mask[0, 1, :len(kp1)] = True
        height, width = images[0].shape[2:]
        matches, scores, _, _, _ = matcher._match_image_pair(kps, desc, height, width, mask=mask)

    m0 = matches[0, 0].detach().cpu().numpy()
    s0 = scores[0, 0].detach().cpu().numpy()
    valid = (m0 >= 0) & (m0 < len(kp1)) & (s0 > threshold)
    pad_kp0 = torch.nn.functional.pad(kp0, (0, 0, 0, max(0, n - len(kp0))))
    return {
        "keypoints0": pad_kp0[:len(m0)][valid].detach().cpu().numpy().astype(float),
        "keypoints1": kp1[m0[valid]].detach().cpu().numpy().astype(float),
        "scores": s0[valid].astype(float),
        "num_keypoints0": len(kp0),
        "num_keypoints1": len(kp1),
    }
