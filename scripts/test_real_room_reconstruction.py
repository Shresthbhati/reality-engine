"""Repeatable real-room reconstruction test on the local `test images` dataset.

Runs the actual API/worker pipeline (real COLMAP, depth, WorldIR, WorldStore, exports) on
unmodified photographs from `test images`, records stage timeline, outputs, resource evidence,
WorldStore reload after a fresh app process, and export results. Never invents a stage or metric.

    python scripts/test_real_room_reconstruction.py --count 12

Requires the shared GPU lock ~/.reality_engine/gpu.lock to be free (S.2); acquires and releases it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.integration.test_progressive_product_journey import _post, _settle, app_client


def _photo_number(p: Path) -> int:
    m = re.match(r"photo_(\d+)_", p.name)
    return int(m.group(1)) if m else 10**9


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _ply_vertices(raw: bytes) -> int | None:
    m = re.search(rb"element vertex (\d+)", raw[:4000])
    return int(m.group(1)) if m else None


def run(args: argparse.Namespace) -> dict[str, Any]:
    lock = Path.home() / ".reality_engine" / "gpu.lock"
    if lock.exists():
        raise RuntimeError(f"GPU lock held by another agent: {lock}; per S.2 do not steal it")
    lock.mkdir(parents=False)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    t0 = time.time()
    try:
        all_photos = sorted(Path(args.images).glob("*.[jJ][pP][gG]"), key=_photo_number)
        photos = all_photos[args.offset:args.offset + args.count]
        if not photos:
            raise RuntimeError(f"no photos in {args.images} at offset {args.offset} count {args.count}")
        with app_client(root) as c:
            upload = _post(c, photos)
            wid = upload["world_id"]
            # Follow the real job to a terminal state, recording stage transitions.
            job_id = upload.get("job_id")
            timeline: list[dict[str, Any]] = []
            if job_id:
                seen: tuple[str, str | None] | None = None
                while True:
                    j = c.get(f"/api/jobs/{job_id}").json()
                    key = (j["status"], j.get("stage"))
                    if key != seen:
                        timeline.append({"t_s": round(time.time() - t0, 2), "status": j["status"], "stage": j.get("stage")})
                        seen = key
                    if j["status"] in ("succeeded", "partial", "failed", "cancelled"):
                        break
                    time.sleep(0.4)
            st = _settle(c, wid)
            world_resp = c.get(f"/api/worlds/{wid}/worldir")
            cameras_resp = c.get(f"/api/worlds/{wid}/cameras")
            points_resp = c.get(f"/api/worlds/{wid}/points")
            versions_resp = c.get(f"/api/worlds/{wid}/versions")
            world = world_resp.json() if world_resp.status_code == 200 else None
            exports: dict[str, Any] = {}
            if world is not None:
                for fmt in ("glb", "floorplan_pdf", "dxf", "ifc"):
                    try:
                        r = c.post(f"/api/worlds/{wid}/export", json={"format": fmt})
                        exports[fmt] = {"status_code": r.status_code,
                                        "size_bytes": len(r.content),
                                        "sha256": hashlib.sha256(r.content).hexdigest(),
                                        "body_preview": r.text[:300] if r.status_code != 200 else None}
                    except Exception as exc:  # noqa: BLE001 -- record real export failure
                        exports[fmt] = {"error": f"{type(exc).__name__}: {exc}"}
            first = {
                "worldir": world, "worldir_sha256": _digest(world) if world is not None else None,
                "cameras": cameras_resp.json() if cameras_resp.status_code == 200 else None,
                "points_content_type": points_resp.headers.get("content-type"),
                "points_size_bytes": len(points_resp.content),
                "points_vertices": _ply_vertices(points_resp.content),
                "versions": versions_resp.json() if versions_resp.status_code == 200 else None,
            }
        # New app process over the same root (importlib.reload + fresh TestClient): persistence proof.
        with app_client(root) as c2:
            reload_resp = c2.get(f"/api/worlds/{wid}/worldir")
            reloaded = reload_resp.json() if reload_resp.status_code == 200 else None
        return {
            "status": "EXECUTED",
            "dataset": {"folder": str(Path(args.images).resolve()), "selected": [p.name for p in photos],
                        "count": len(photos), "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in photos}},
            "storage_root": str(root.resolve()),
            "wall_s": round(time.time() - started, 2),
            "upload": upload, "job_timeline": timeline, "settled_status": st,
            "http": {"worldir": world_resp.status_code, "cameras": cameras_resp.status_code,
                     "points": points_resp.status_code, "versions": versions_resp.status_code,
                     "reload_worldir": reload_resp.status_code},
            "first_run": first,
            "restart_reload": {"worldir_sha256": _digest(reloaded) if reloaded is not None else None,
                               "survives_restart": (reloaded is not None and
                                                   _digest(reloaded) == first["worldir_sha256"])},
            "exports": exports,
        }
    finally:
        try:
            lock.rmdir()
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", type=Path, default=Path("test images"))
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--root", type=Path, default=Path("C:/Users/shres/AppData/Local/Temp/opencode/real_room_run"))
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/test_images_room_reconstruction.json"))
    args = ap.parse_args()
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    brief = {
        "status": result["status"], "wall_s": result["wall_s"],
        "job_timeline": result["job_timeline"],
        "state": result["settled_status"].get("state"),
        "model": result["settled_status"].get("model"),
        "versions": len((result["first_run"]["versions"] or {}).get("items", [])),
        "points_vertices": result["first_run"]["points_vertices"],
        "survives_restart": result["restart_reload"]["survives_restart"],
        "exports": {k: v.get("status_code", v.get("error")) for k, v in result["exports"].items()},
        "report": str(args.out),
    }
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
