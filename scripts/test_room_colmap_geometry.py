"""Persist real COLMAP sparse (+ optional dense) geometry for the local `test images` room.

Runs the actual ColmapReconstructionBackend with a ColmapSession so sparse/dense model files are
retained for independent geometric inspection. Never fabricates points or cameras.

    python scripts/test_room_colmap_geometry.py --count 12 --dense
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evidence import EvidenceKind, EvidenceItem
from reconstruction.backend.colmap_backend import ColmapReconstructionBackend
from reconstruction.backend.colmap_config import ColmapConfig
from reconstruction.colmap_session import ColmapSession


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
        except Exception:  # noqa: BLE001
            pass
        stop.wait(0.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", type=Path, default=Path("test images"))
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--workspace", type=Path, default=Path("C:/Users/shres/AppData/Local/Temp/opencode/colmap_room12"))
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/test_images_colmap_geometry.json"))
    args = ap.parse_args()
    lock = Path.home() / ".reality_engine" / "gpu.lock"
    if lock.exists():
        raise RuntimeError(f"GPU lock held: {lock}; per S.2 do not steal it")
    lock.mkdir(parents=False)
    args.workspace.mkdir(parents=True, exist_ok=True)
    stop, peak = threading.Event(), [0.0]
    th = threading.Thread(target=_vram_poller, args=(stop, peak), daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        photos = sorted(args.images.glob("*.[jJ][pP][gG]"), key=_num)[:args.count]
        ev = []
        sha_to_name = {}
        for p in photos:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            sha_to_name[sha[:16]] = p.name
            ev.append(EvidenceItem(id=sha[:16], kind=EvidenceKind.PHOTO,
                                   source_uri=str(p.resolve()), sha256=sha, metadata={"filename": p.name}))
        session = ColmapSession(args.workspace)
        cfg = ColmapConfig(dense_mvs=args.dense, deterministic=True)
        backend = ColmapReconstructionBackend(config=cfg, session=session)
        res = backend.reconstruct(ev)
        wall = round(time.perf_counter() - t0, 2)
        sparse_files = sorted(str(p.relative_to(args.workspace)) for p in args.workspace.rglob("*.txt")
                              if p.name in ("cameras.txt", "images.txt", "points3D.txt"))
        dense_files = sorted(str(p.relative_to(args.workspace)) for p in args.workspace.rglob("*")
                             if p.is_file() and p.suffix.lower() in (".ply", ".bin"))
        report = {
            "status": "EXECUTED", "wall_s": wall,
            "peak_gpu_used_mb": round(peak[0], 1),
            "workspace": str(args.workspace.resolve()),
            "config": {"dense_mvs": args.dense, "deterministic": True},
            "registration_status": str(res.registration_status),
            "n_input": len(photos), "n_cameras": len(res.camera_poses),
            "n_sparse_points": len(res.points), "n_dense_points": len(res.dense_points),
            "registration_stats": res.registration_stats,
            "registered_photos": [sha_to_name.get(str(getattr(p, "evidence_id", "")), "unknown")
                                  for p in res.camera_poses],
            "sparse_model_files": sparse_files,
            "dense_artifact_files": dense_files[:30],
            "dense_report": getattr(res, "dense_report", None),
        }
    except Exception as exc:  # noqa: BLE001 -- preserve real failure
        report = {"status": "FAILED", "wall_s": round(time.perf_counter() - t0, 2),
                  "error": f"{type(exc).__name__}: {exc}"}
    finally:
        stop.set()
        th.join(timeout=3)
        try:
            lock.rmdir()
        except OSError:
            pass
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["status"] == "EXECUTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
