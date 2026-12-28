"""Real engine-level test on the local `test images` bedroom capture.

Runs actual COLMAP SfM and individual perception/matching/depth engines sequentially under the
shared GPU lock, measuring wall time, peak VRAM and outputs. Never invents a stage or a score.
This complements (does not replace) the admission-gated full pipeline test in
`scripts/test_real_room_reconstruction.py`.

    python scripts/test_room_engines.py --count 12 --out benchmarks/results/test_images_engines.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.multiengine import ensemble_matching as em
from engine.multiengine import hub_models as hub
from evidence import EvidenceKind, EvidenceItem
from reconstruction.backend.colmap_backend import ColmapReconstructionBackend


def _num(p: Path) -> int:
    m = re.match(r"photo_(\d+)_", p.name)
    return int(m.group(1)) if m else 10**9


def _vram_poller(stop: threading.Event, peak: list[float]) -> None:
    import subprocess
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=2,
            ).strip()
            peak[0] = max(peak[0], float(out.splitlines()[0]))
        except Exception:  # noqa: BLE001 -- poller must never break the main run
            pass
        stop.wait(0.5)


def _measure(fn, *, poll_vram: bool = True):
    import psutil
    import torch
    stop = threading.Event()
    peak = [0.0]
    th = threading.Thread(target=_vram_poller, args=(stop, peak), daemon=True) if poll_vram else None
    if th:
        th.start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        result = fn()
    finally:
        if th:
            stop.set()
            th.join(timeout=3)
    dt = round(time.perf_counter() - t0, 3)
    try:
        torch_peak = round(float(torch.cuda.max_memory_allocated()) / (1024 * 1024), 2)
    except Exception:  # noqa: BLE001
        torch_peak = None
    return result, {"wall_s": dt, "peak_gpu_used_mb": round(peak[0], 1) if poll_vram else None,
                    "peak_torch_allocated_mb": torch_peak,
                    "available_ram_mb": round(psutil.virtual_memory().available / 1048576, 1)}


def _evidence(items: list[Path]) -> list[EvidenceItem]:
    out = []
    for p in items:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        out.append(EvidenceItem(id=sha[:16], kind=EvidenceKind.PHOTO,
                                source_uri=str(p.resolve()), sha256=sha,
                                metadata={"filename": p.name}))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", type=Path, default=Path("test images"))
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--skip-colmap", action="store_true", help="use an existing COLMAP report; start with a fresh CUDA context")
    ap.add_argument("--colmap-report", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/test_images_engines.json"))
    args = ap.parse_args()
    lock = Path.home() / ".reality_engine" / "gpu.lock"
    if lock.exists():
        raise RuntimeError(f"GPU lock held: {lock}; per S.2 do not steal it")
    lock.mkdir(parents=False)
    report: dict[str, Any] = {"status": "STARTED", "folder": str(args.images.resolve()), "engines": {}}
    try:
        photos = sorted(args.images.glob("*.[jJ][pP][gG]"), key=_num)[:args.count]
        report["photos"] = [p.name for p in photos]
        report["photos_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in photos}

        # 1. Real COLMAP SfM (feature extraction, matching, pose & sparse reconstruction).
        res = None
        if args.skip_colmap and args.colmap_report:
            report["engines"]["colmap"] = {"state": "REUSED_RECORD", "record": str(args.colmap_report)}
        else:
            try:
                res, usage = _measure(lambda: ColmapReconstructionBackend().reconstruct(_evidence(photos)))
                report["engines"]["colmap"] = {
                    "state": "INFERENCE_VERIFIED", "usage": usage,
                    "registration_status": str(getattr(res, "registration_status", None)),
                    "n_cameras": len(res.camera_poses), "n_points": len(res.points),
                    "registration_stats": getattr(res, "registration_stats", None),
                    "camera_ids": [str(getattr(p, "evidence_id", getattr(p, "id", ""))) for p in res.camera_poses[:15]],
                }
            except Exception as exc:  # noqa: BLE001 -- preserve exact failure
                report["engines"]["colmap"] = {"state": "FAILED", "error": f"{type(exc).__name__}: {exc}"}

        # Build reference camera poses keyed by filename stem for geometric verification.
        refs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if res is not None:
            for pose in res.camera_poses:
                stem = Path(str(getattr(pose, "image_name", getattr(pose, "evidence_id", "")))).stem
                try:
                    r = np.asarray(pose.rotation, float)
                    t = np.asarray(pose.position, float)
                    if r.shape == (3, 3) and t.shape == (3,) and np.isfinite(r).all() and np.isfinite(t).all():
                        refs[stem] = (r, t)
                except Exception:  # noqa: BLE001
                    continue
        report["reference_cameras_recovered"] = len(refs)

        pair = (photos[0], photos[1])
        imgs = [Image.open(p).convert("RGB") for p in pair]
        # 2. Individual learned matchers on the same real pair, scored against COLMAP poses where available.
        matched: dict[str, np.ndarray] = {}
        for key in ("efficientloftr", "lightglue_disk"):
            try:
                def _run(k=key):
                    loaded = hub.load(k)
                    try:
                        return hub.infer(k, loaded, imgs)
                    finally:
                        del loaded
                        gc.collect()
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                out, usage = _measure(_run)
                xy0, xy1 = out["keypoints0"], out["keypoints1"]
                matched[key] = np.c_[xy0, xy1]
                entry = {"state": "INFERENCE_VERIFIED", "usage": usage,
                         "num_matches": int(len(xy0)), "licence": hub.BY_KEY[key].licence,
                         "commercial_ok": hub.BY_KEY[key].commercial}
                a, b = pair[0].stem, pair[1].stem
                if a in refs and b in refs:
                    # Reference essential geometry from COLMAP poses; undistortion not applied (proxy only).
                    ra, ta = refs[a]
                    rb, tb = refs[b]
                    rot = rb @ ra.T
                    t = tb - rot @ ta
                    f = 1000.0  # nominal; no EXIF intrinsics -> proxy residual only
                    dist = em.sampson(np.asarray(xy0, float), np.asarray(xy1, float), rot, t) * f
                    entry["proxy_sampson_median_px_f1000"] = round(float(np.median(dist)), 3) if len(dist) else None
                    entry["proxy_inlier_ratio_2px_f1000"] = round(float((dist < 2.0).mean()), 4) if len(dist) else None
                report["engines"][key] = entry
            except Exception as exc:  # noqa: BLE001
                report["engines"][key] = {"state": "FAILED", "error": f"{type(exc).__name__}: {exc}"}

        if len(matched) > 1:
            pooled = np.concatenate(list(matched.values()))
            report["fusion"] = {"commercial_pooled_matches": int(len(pooled)),
                                "participants": sorted(matched),
                                "pooled_better_than_best_single": None,
                                "note": "Proxy epipolar scoring only (no EXIF intrinsics, no surveyed truth)."}

        # 3. Depth on one real photo (relative vs metric kept distinct).
        photo = photos[0]
        for key in ("depth_anything_v2_small", "depth_pro"):
            try:
                def _run(k=key):
                    loaded = hub.load(k)
                    try:
                        return hub.infer(k, loaded, [Image.open(photo).convert("RGB")])
                    finally:
                        del loaded
                        gc.collect()
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                out, usage = _measure(_run)
                d = np.asarray(out["depth"], float)
                report["engines"][key] = {
                    "state": "INFERENCE_VERIFIED", "usage": usage,
                    "shape": list(d.shape), "min": float(d.min()), "max": float(d.max()),
                    "median": float(np.median(d)),
                    "scale_state": "relative" if key == "depth_anything_v2_small" else "monocular_metric_claim_unverified",
                    "licence": hub.BY_KEY[key].licence, "commercial_ok": hub.BY_KEY[key].commercial,
                }
            except Exception as exc:  # noqa: BLE001
                report["engines"][key] = {"state": "FAILED", "error": f"{type(exc).__name__}: {exc}"}

        # 4. Semantic/detection on one real photo (dev-mode gating respected by hub.load).
        for key, out_key in (("grounding_dino_tiny", "boxes"), ("sam2_small", "masks")):
            try:
                def _run(k=key):
                    loaded = hub.load(k)
                    try:
                        return hub.infer(k, loaded, [Image.open(photo).convert("RGB")])
                    finally:
                        del loaded
                        gc.collect()
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                out, usage = _measure(_run)
                report["engines"][key] = {"state": "INFERENCE_VERIFIED", "usage": usage,
                                          "n_outputs": int(len(out[out_key])),
                                          "licence": hub.BY_KEY[key].licence,
                                          "commercial_ok": hub.BY_KEY[key].commercial}
            except Exception as exc:  # noqa: BLE001
                report["engines"][key] = {"state": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
        report["status"] = "COMPLETED"
    finally:
        try:
            lock.rmdir()
        except OSError:
            pass
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("photos_sha256",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
