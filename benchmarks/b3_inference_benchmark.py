"""Reality Engine B3 inference benchmark harness.

CPU-runnable now; device selectable (cpu|cuda). When the GPU lock releases,
switch DEVICE="cuda" to measure real VRAM/GPU throughput. Never loads more than
one model at a time; reports load_s, infer_s, peak RSS, and (on CUDA) peak VRAM.
Designed for numerical-equivalence checks: run FP32 then a quantised variant on
identical inputs and compare outputs.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import psutil
import torch
from PIL import Image

DEVICE = os.environ.get("REALITY_B3_DEVICE", "cpu")   # "cpu" now, "cuda" when unlocked
IMG_SIZE = (768, 1024)


def peak_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def load_image() -> Image.Image:
    # deterministic synthetic input so FP32 vs quantised comparison is apple-to-apple
    rng = np.random.default_rng(0)
    arr = (rng.random((IMG_SIZE[1], IMG_SIZE[0], 3)) * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def bench_depth(key: str, n_runs: int = 3) -> dict:
    """Load + infer one depth model; report CPU/RAM (and VRAM on CUDA)."""
    from engine.multiengine.hub_models import downloaded, load, infer

    if not downloaded(key):
        return {"key": key, "status": "weights_not_downloaded", "device": DEVICE}

    img = load_image()
    loaded = None
    record = {"key": key, "status": "error", "device": DEVICE}
    try:
        t0 = time.perf_counter()
        loaded = load(key, device=DEVICE)
        load_s = time.perf_counter() - t0
        model, processor, dev = loaded
        model.eval()

        # warmup
        with torch.no_grad():
            _ = infer(key, loaded, [img])

        times = []
        outs = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                out = infer(key, loaded, [img])
            times.append(time.perf_counter() - t0)
            outs.append(out["depth"])

        # numerical self-consistency across runs (determinism check)
        max_diff = float(np.max(np.abs(outs[0] - outs[-1]))) if n_runs > 1 else 0.0

        record = {
            "key": key,
            "status": "ran",
            "device": dev,
            "load_seconds": round(load_s, 3),
            "infer_seconds": round(float(np.mean(times)), 4),
            "infer_seconds_std": round(float(np.std(times)), 4),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "depth_shape": list(outs[0].shape),
            "depth_range": [round(float(outs[0].min()), 3), round(float(outs[0].max()), 3)],
            "deterministic_max_diff": round(max_diff, 6),
        }
        if torch.cuda.is_available() and dev.startswith("cuda"):
            record["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except Exception as exc:  # noqa: BLE001 -- record the failure honestly
        record = {"key": key, "status": "error", "device": DEVICE, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    finally:
        loaded = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="*", default=["depth_anything_v2_small"])
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    results = [bench_depth(k, args.runs) for k in args.keys]
    for r in results:
        print(r)
    return 0 if all(r["status"] in ("ran", "weights_not_downloaded") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
