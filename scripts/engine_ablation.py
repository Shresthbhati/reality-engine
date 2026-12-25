#!/usr/bin/env python3
"""QA01: which engine changes the result? Run one real capture normally, then once with each optional engine off.

The baseline is run a second time (``repeat``): a metric that differs between the two cannot be blamed on an engine.
Each run is ``run_multi_engine_real_capture.py`` in its own process, one at a time. The JSON is rewritten after every
run; running the same command again only does the runs that are not yet ``ok``. Captures accumulate in one file.

Usage:
  python scripts/engine_ablation.py --dataset DIR [--dataset DIR2 ...] [--out FILE] [-- extra run-script args]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

#: SIFT is the CPU baseline matcher and is not optional.
OPTIONAL_ENGINES = ("lightglue_aliked", "grounding_dino", "sam2", "depth_anything", "midas", "maskrcnn")
METRICS = ("registered_cameras", "reprojection_error_px", "wall_count", "openings")
GPU_LIMIT_MB = 1024.0
RUN_TIMEOUT_S = 4 * 3600
NOTICE = ("Without measured rooms this shows difference, not accuracy: a changed number is not a better or worse one. "
          "Limits: the run script builds the world from the legacy detection flow with no camera poses, so engines of the "
          "multi-engine pass only add evidence; peak GPU memory is that pass only.")
_STATUS = {"succeeded": "ran", "partial": "ran", "failed": "failed", "timed_out": "failed", "invalid_output": "failed",
           "cancelled": "failed"}  # everything else (unavailable, skipped, deferred) did not run


class GpuBusy(RuntimeError):
    pass


def gpu_used_mb() -> float | None:
    """Graphics memory in use on the fullest GPU, or None when it cannot be measured."""
    try:
        exe = shutil.which("nvidia-smi")
        out = subprocess.run([exe or "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return max(float(line) for line in out.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def disable(engine_id: str) -> None:
    """Turn one engine off in THIS process: multi-engine registry, detection-flow adapters and depth list."""
    from apps.api import evidence_world_stage as stage
    from perception import engine_adapters, engine_orchestrator

    register, flow = engine_adapters.register_all_engines, stage._default_flow_inputs

    def register_without() -> list[str]:
        names = register()
        engine_orchestrator.unregister_engine(engine_id)
        return [n for n in names if n != engine_id]

    def flow_without() -> tuple[Any, Any, Any]:
        registry, adapters, probe = flow()
        off = {engine_id, "mask_rcnn" if engine_id == "maskrcnn" else engine_id}
        return registry, {k: v for k, v in adapters.items() if k not in off}, probe

    engine_adapters.register_all_engines = register_without
    stage._default_flow_inputs = flow_without
    depth = os.environ.get(stage.ENV_DEPTH_ENGINES, "")
    os.environ[stage.ENV_DEPTH_ENGINES] = ",".join(e.strip() for e in depth.split(",") if e.strip() not in ("", engine_id))


def record_from_report(report: dict[str, Any], entity_types: list[str] | None) -> dict[str, Any]:
    """The measured facts of one run. A value the run did not measure is None, never 0."""
    s1 = report.get("stage1_registration") or {}
    s2 = report.get("stage2_production_run") or {}
    ba = s1.get("bundle_adjustment") or {}
    solved = ba.get("status") == "optimised"
    cameras = ba.get("n_cameras") if solved else None
    if cameras is not None:
        cameras -= len(ba.get("unobservable_cameras") or [])
    engines: dict[str, str] = {}
    for row in [*(s1.get("engine_executions") or []), *(s2.get("engine_executions") or [])]:
        status = _STATUS.get(row.get("status"), "unavailable")
        if engines.get(row["engine_id"]) != "failed":  # a failure in either stage stays a failure
            engines[row["engine_id"]] = status
    ok = s2.get("status") in ("complete", "partial")
    walls = None if entity_types is None else entity_types.count("wall")
    openings = None if entity_types is None else sum(entity_types.count(t) for t in ("door", "window", "opening"))
    return {"status": "ok" if ok else "failed",
            "error": None if ok else f"production run status: {s2.get('status')}",
            "registered_cameras": cameras,
            "reprojection_error_px": ba.get("final_median_reprojection_px") if solved else None,
            "wall_count": walls, "openings": openings, "peak_gpu_mb": s2.get("vram_peak_mb"),
            "world_status": (s2.get("world_ir") or {}).get("status"),
            "n_observations": s2.get("n_observations"), "engines": engines}


def run_child(dataset: Path, off: str | None, run_dir: Path, extra: tuple[str, ...] = ()) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    report_file = run_dir / "report.json"
    report_file.unlink(missing_ok=True)  # a report left by an earlier attempt is not this run's result
    log = run_dir / "log.txt"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", off or "-",
           "--dataset", str(dataset), "--out", str(run_dir), *extra]
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        code = subprocess.run(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT, timeout=RUN_TIMEOUT_S).returncode
    seconds = round(time.perf_counter() - t0, 1)
    if code != 0 or not report_file.is_file():
        tail = " | ".join(log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:])
        return {"status": "failed", "error": f"exit {code}: {tail}", "time_s": seconds}
    report = json.loads(report_file.read_text(encoding="utf-8"))
    s2 = report.get("stage2_production_run") or {}
    types = None
    if (s2.get("world_ir") or {}).get("status") == "persisted":
        from worldstore.store import WorldStore

        world = WorldStore(Path(s2["run_dir"]) / "worldstore").load_version(s2["world_ir"]["version_id"])
        types = [e.type.value for e in world.entities.values()]
    return {**record_from_report(report, types), "time_s": seconds}


def _verdict(engine: str, base: dict[str, Any], off: dict[str, Any] | None,
             repeat: dict[str, Any] | None) -> tuple[str, dict[str, list[Any]]]:
    if base["status"] != "ok":
        return "baseline_failed", {}
    status = base["engines"].get(engine, "not_reported")
    if status != "ran":
        return status, {}
    if off is None or off["status"] != "ok":
        return "run_failed", {}
    if off["engines"].get(engine) == "ran":
        return "not_disabled", {}

    def value(rec: dict[str, Any], key: str) -> Any:
        v = rec.get(key)
        return round(v, 3) if isinstance(v, float) else v

    diff = {k: [value(base, k), value(off, k)] for k in METRICS if value(base, k) != value(off, k)}
    repeated = repeat is not None and repeat["status"] == "ok"
    noisy = {k for k in METRICS if repeated and value(base, k) != value(repeat, k)}
    if diff:
        if not repeated:
            return "changed_unrepeated", diff
        return ("changed" if set(diff) - noisy else "within_noise"), diff
    # no walls in the baseline: the world build had nothing to change, so equal zeros prove nothing
    unmeasured = not repeated or noisy or not base.get("wall_count") or any(base.get(k) is None for k in METRICS)
    return ("not_measured" if unmeasured else "no_change"), {}


def _save(result: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out)


def ablate(datasets: list[str], out: Path, *, run=run_child, gpu_used=gpu_used_mb,
           engines: tuple[str, ...] = OPTIONAL_ENGINES) -> dict[str, Any]:
    result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"notice": NOTICE, "captures": {}}
    for dataset in datasets:
        capture = result["captures"].setdefault(str(dataset), {"runs": {}, "table": {}})
        runs = capture["runs"]
        for off in (None, *engines, "repeat"):
            name = "repeat" if off == "repeat" else f"off:{off}" if off else "baseline"
            if runs.get("baseline", {}).get("status") == "failed" and off:
                break
            if runs.get(name, {}).get("status") != "ok":
                used = gpu_used()
                if used is None or used > GPU_LIMIT_MB:
                    raise GpuBusy(f"not starting {name}: graphics memory in use is "
                                  f"{'unknown' if used is None else f'{used:.0f} MB'} (limit {GPU_LIMIT_MB:.0f} MB)")
                run_dir = out.parent / "runs" / out.stem / Path(dataset).name / (off or "baseline")
                print(f"[ablation] {dataset}: {name}", flush=True)
                try:
                    runs[name] = run(Path(dataset), None if off == "repeat" else off, run_dir)
                except Exception as exc:  # noqa: BLE001 -- recorded; the other runs still happen
                    runs[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "engines": {}}
            for engine in engines:
                if f"off:{engine}" in runs or runs["baseline"]["status"] != "ok":
                    verdict, diff = _verdict(engine, runs["baseline"], runs.get(f"off:{engine}"), runs.get("repeat"))
                    capture["table"][engine] = {"baseline_status": runs["baseline"].get("engines", {}).get(engine),
                                                "verdict": verdict, "differences": diff}
            result["removal_candidates"] = [
                e for e in engines
                if sum(c["table"].get(e, {}).get("verdict") == "no_change" for c in result["captures"].values()) >= 3]
            _save(result, out)
    return result


def main() -> int:
    if sys.argv[1:2] == ["--child"]:
        off, rest = sys.argv[2], sys.argv[3:]
        if off != "-":
            disable(off)
        import run_multi_engine_real_capture as capture_run

        sys.argv = [capture_run.__file__, *rest]
        return capture_run.main()
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[: argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path,
                    default=REPO / "benchmarks" / "results" / "engine_ablation" / f"{time.strftime('%Y-%m-%d')}.json")
    args = ap.parse_args(argv)
    missing = [str(d) for d in args.dataset if not (d / "images").is_dir()]
    if missing:
        print(f"REFUSED: no images/ folder in {missing}", file=sys.stderr)
        return 2
    try:
        result = ablate([str(d.resolve()) for d in args.dataset], args.out.resolve(),
                        run=lambda d, off, run_dir: run_child(d, off, run_dir, tuple(extra)))
    except GpuBusy as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    print(NOTICE)
    for name, capture in result["captures"].items():
        for engine, row in sorted(capture["table"].items()):
            print(f"{Path(name).name:24} {engine:18} {row['verdict']:16} {row['differences'] or ''}")
    print("removal candidates (report only):", result["removal_candidates"])
    print("report:", args.out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
