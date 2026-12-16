"""Repeatable benchmark: production python SfM backend + BA on a real capture.

Runs ``PythonSfMReconstructionBackend`` (the production pure-Python SfM path,
not the measurement harness) over the first N sorted dataset images with
reference-model intrinsics rescaled to the images' actual size, and records
inputs, environment, runtime, registration/track counts and the BA
before/after diagnostics as JSON.

Agreement with any reference model is NOT scored here and no physical
accuracy or metric-scale claim is made: this measures the backend's own
internal reprojection consistency on real photographs.

Usage:
    python scripts/benchmark_python_backend_ba.py [--max-images 12] [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _reference_intrinsics(dataset: Path, image_size: tuple[int, int]) -> dict | None:
    """First camera from sparse/cameras.txt, rescaled to the image size."""
    cams = dataset / "sparse" / "cameras.txt"
    if not cams.exists():
        return None
    for line in cams.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            model_w, model_h = int(parts[2]), int(parts[3])
            params = [float(v) for v in parts[4:]]
        except ValueError:
            continue
        if model_w <= 0 or model_h <= 0:
            continue
        sx, sy = image_size[0] / model_w, image_size[1] / model_h
        # SIMPLE_RADIAL: (f, cx, cy, k1); PINHOLE: (fx, fy, cx, cy, ...)
        return {"fx": params[0] * sx, "fy": params[0] * sy if parts[1] == "SIMPLE_RADIAL" else params[1] * sy,
                "cx": params[-3] * sx if parts[1] == "SIMPLE_RADIAL" else params[2] * sx,
                "cy": params[-2] * sy if parts[1] == "SIMPLE_RADIAL" else params[3] * sy,
                "width": image_size[0], "height": image_size[1],
                "source_model": parts[1], "source_size": [model_w, model_h]}
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=REPO / "datasets" / "south_building")
    ap.add_argument("--max-images", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dataset = args.dataset.resolve()
    images = sorted(str(p) for p in (dataset / "images").glob("*.[jJ][pP][gG]"))[: args.max_images]
    if len(images) < 2:
        print(f"REFUSED: fewer than 2 images in {dataset}/images", file=sys.stderr)
        return 2

    import cv2
    import numpy as np

    from evidence.session import EvidenceItem, EvidenceKind
    from reconstruction.backend.python_backend import PythonSfMReconstructionBackend

    probe = cv2.imread(images[0], cv2.IMREAD_GRAYSCALE)
    if probe is None:
        print(f"REFUSED: cannot read first image {images[0]}", file=sys.stderr)
        return 2
    size = (int(probe.shape[1]), int(probe.shape[0]))
    intrinsics = _reference_intrinsics(dataset, size)

    evidence = [
        EvidenceItem(id=f"ev{i}", source_uri=str(p), kind=EvidenceKind.PHOTO,
                     metadata={"intrinsics": intrinsics} if intrinsics else {})
        for i, p in enumerate(images)
    ]
    backend = PythonSfMReconstructionBackend()
    t0 = time.perf_counter()
    result = backend.reconstruct(evidence)
    wall = time.perf_counter() - t0

    ba = result.registration_stats.get("bundle_adjustment") or {}
    report = {
        "dataset": {"path": str(dataset), "image_count": len(images), "image_size": list(size),
                    "inputs": [{"path": p,
                                "sha256_prefix": hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16],
                                "bytes": Path(p).stat().st_size} for p in images]},
        "backend": {"class": "reconstruction.backend.python_backend.PythonSfMReconstructionBackend",
                    "pair_strategy": "strides 1-2, deterministic",
                    "intrinsics": intrinsics,
                    "intrinsics_source": result.registration_stats.get("intrinsics_source")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "cv2": getattr(cv2, "__version__", "?"), "numpy": np.__version__},
        "runtime_s": round(wall, 2),
        "registration_status": result.registration_status,
        "cameras_registered": len(result.camera_poses),
        "camera_positions": [[round(float(v), 6) for v in pose.position] for pose in result.camera_poses],
        "n_points": len(result.points),
        "n_tracks": result.registration_stats.get("n_tracks"),
        "n_observations": result.registration_stats.get("n_observations"),
        "n_good_pairs": result.registration_stats.get("n_good_pairs"),
        "n_pairs": result.registration_stats.get("n_pairs"),
        "unregistered_cameras": result.registration_stats.get("unregistered_cameras"),
        "bundle_adjustment": ba,
        "note": ("internal reprojection consistency of the production python backend on real "
                 "photographs, in model units (scale anchored at the initial baseline); "
                 "no metric scale and no survey/physical accuracy is claimed"),
    }
    out = args.out or (dataset / "runs" / f"python_backend_ba_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("runtime_s", "registration_status", "cameras_registered", "n_points",
                       "n_tracks", "n_observations", "n_good_pairs")}, indent=1, default=str))
    print("BA:", json.dumps(ba, default=str)[:600])
    print("report:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
