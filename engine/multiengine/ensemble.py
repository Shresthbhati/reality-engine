"""Depth ensemble: every model independently, every output kept, then compared, fused and scored.

Rules this module holds to:

* A hypothesis is immutable: content-addressed, never overwritten, checked again on read.
* Models from one family share training lineage, so a family is one vote however many members it has.
* The fused map is only called better when it beats, on points nothing was fitted to, the single model that
  looked best on the fitting points. Agreement between models is never counted as accuracy.
* The reference is COLMAP's sparse multi-view points: independent of the depth models, but not a survey.

    REALITY_DEV_MODE=1 python -m engine.multiengine.ensemble
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from engine.multiengine import hub_models as hub

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets" / "south_building"
REPORT = ROOT / "benchmarks" / "ensemble" / "south_building_depth.json"
_MIN_POINTS = 40
# Fixed before any score was seen: a region needs this many fit points to get its own weights.
_MIN_REGION_POINTS = 30
_REGION_MODEL = "oneformer_ade"
_SEEDS = range(5)


def family(key: str) -> str:
    for prefix, name in (("depth_anything", "depth_anything"), ("dpt_", "midas_dpt")):
        if key.startswith(prefix):
            return name
    return key


# ---------------------------------------------------------------- hypotheses
class HypothesisStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def find(self, key: str, revision: str, input_sha: str) -> dict | None:
        path = self.root / f"{self._id(key, revision, input_sha)}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def put(self, key: str, revision: str, input_sha: str, depth: np.ndarray, **facts) -> dict:
        """Record one model's output for one input. A second put for the same three keeps the first."""
        existing = self.find(key, revision, input_sha)
        if existing:
            return existing
        buffer = io.BytesIO()
        np.save(buffer, np.asarray(depth, np.float32))
        data = buffer.getvalue()
        record = {"id": self._id(key, revision, input_sha), "model": key, "revision": revision, "input_sha256": input_sha,
                  "output_sha256": hashlib.sha256(data).hexdigest(), **facts}
        (self.root / f"{record['id']}.npy").write_bytes(data)
        with open(self.root / f"{record['id']}.json", "x", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        return record

    def depth(self, record: Mapping) -> np.ndarray:
        data = (self.root / f"{record['id']}.npy").read_bytes()
        if hashlib.sha256(data).hexdigest() != record["output_sha256"]:
            raise ValueError(f"hypothesis {record['id']} of {record['model']} no longer matches its recorded hash")
        return np.load(io.BytesIO(data))

    @staticmethod
    def _id(key: str, revision: str, input_sha: str) -> str:
        return hashlib.sha256(f"{key}\n{revision}\n{input_sha}".encode()).hexdigest()[:32]


def run_branches(store: HypothesisStore, keys: list[str], photos: list[Path]) -> tuple[dict, dict]:
    """``{photo name: {model: record}}`` and ``{model: why it failed}``. One model at a time: one GPU."""
    out: dict[str, dict] = {p.name: {} for p in photos}
    failed: dict[str, str] = {}
    shas = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in photos}
    for key in keys:
        revision = hub.BY_KEY[key].revision
        loaded = None
        try:
            for photo in photos:
                record = store.find(key, revision, shas[photo])
                if record is None:
                    loaded = loaded or hub.load(key)
                    start = time.perf_counter()
                    depth = hub.infer(key, loaded, [Image.open(photo).convert("RGB")])["depth"]
                    record = store.put(key, revision, shas[photo], depth, seconds=round(time.perf_counter() - start, 3))
                out[photo.name][key] = record
        except Exception as exc:  # noqa: BLE001 -- one branch failing is recorded, the others still run
            failed[key] = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            loaded = None
            _free()
    return out, failed


def region_map(store: HypothesisStore, photo: Path, loaded: list) -> tuple[np.ndarray, dict]:
    """(semantic class id per pixel, ``{id: name}``) of one photo, kept as a hypothesis like the depth maps."""
    revision, sha = hub.BY_KEY[_REGION_MODEL].revision, hashlib.sha256(photo.read_bytes()).hexdigest()
    record = store.find(_REGION_MODEL, revision, sha)
    if record is None:
        if not loaded:
            loaded.append(hub.load(_REGION_MODEL))
        out = hub.infer(_REGION_MODEL, loaded[0], [Image.open(photo).convert("RGB")])
        ids = [int(i) for i in np.unique(out["segmentation"])]
        record = store.put(_REGION_MODEL, revision, sha, out["segmentation"], labels=dict(zip(map(str, ids), out["labels"])))
    return store.depth(record).astype(int), {int(k): v for k, v in record["labels"].items()}


def _free() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- comparison and fusion
def align(pred: np.ndarray, z: np.ndarray) -> tuple[float, float, bool]:
    """Fit ``z`` to predictions as depth (z = a*p + b) or as inverse depth (1/z = a*p + b), whichever
    fits these points better, ignoring the worst 15%. Returns (a, b, inverse)."""
    best = None
    for inverse in (False, True):
        target = 1.0 / z if inverse else z
        keep = np.ones(len(z), bool)
        for _ in range(3):
            a, b = np.linalg.lstsq(np.stack([pred[keep], np.ones(keep.sum())], 1), target[keep], rcond=None)[0]
            error = np.abs(_apply(pred, a, b, inverse) - z) / z
            keep = error <= np.percentile(error, 85)
        score = float(error[keep].mean())
        if best is None or score < best[0]:
            best = (score, float(a), float(b), inverse)
    return best[1], best[2], best[3]


def _apply(pred: np.ndarray, a: float, b: float, inverse: bool) -> np.ndarray:
    value = a * pred + b
    return 1.0 / np.maximum(value, 1e-3) if inverse else np.maximum(value, 1e-3)


def abs_rel(predicted: np.ndarray, z: np.ndarray) -> float:
    return float(np.median(np.abs(predicted - z) / z))


def fuse(aligned: Mapping[str, np.ndarray], weights: Mapping[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(fused, disagreement). Members of a family are collapsed first, so copies cannot outvote a lone model.
    Across families: the weighted median. Disagreement is the median relative distance from it."""
    groups: dict[str, list[str]] = {}
    for key in sorted(aligned):
        groups.setdefault(family(key), []).append(key)
    values = np.stack([np.median(np.stack([aligned[k] for k in keys]), 0) for keys in groups.values()])
    weight = np.array([np.mean([(weights or {}).get(k, 1.0) for k in keys]) for keys in groups.values()])
    order = np.argsort(values, 0)
    ranked = np.take_along_axis(values, order, 0)
    total = np.cumsum(weight[order], 0)
    fused = np.take_along_axis(ranked, np.argmax(total >= total[-1] / 2 - 1e-12, 0)[None], 0)[0]
    return fused, np.median(np.abs(values - fused) / fused, 0)


def fuse_by_region(aligned: Mapping[str, np.ndarray], z: np.ndarray, region: np.ndarray, fit: np.ndarray,
                   held: np.ndarray, weights: Mapping[str, float]) -> tuple[np.ndarray, dict]:
    """(fused held points, ``{region id: best model on its fit points}``). Each region large enough to judge is
    weighted by the errors inside it; the rest keep the global ``weights``. Only ``fit`` points set weights."""
    fused, best = np.empty(len(held)), {}
    for value in np.unique(region[held]):
        inside = region[held] == value
        here = fit[region[fit] == value]
        local = weights
        if len(here) >= _MIN_REGION_POINTS:
            errors = {k: abs_rel(v[here], z[here]) for k, v in aligned.items()}
            local = {k: 1.0 / max(e, 1e-3) ** 2 for k, e in errors.items()}
            best[int(value)] = min(errors, key=errors.get)
        fused[inside] = fuse({k: v[held[inside]] for k, v in aligned.items()}, local)[0]
    return fused, best


def evaluate(depths: Mapping[str, np.ndarray], uv: np.ndarray, z: np.ndarray, seed: int = 0,
             regions: np.ndarray | None = None) -> dict:
    """Align every model on half the reference points and score it, and the fusions, on the other half."""
    order = np.random.default_rng(seed).permutation(len(z))
    fit, held = order[: len(z) // 2], order[len(z) // 2 :]
    col, row = uv[:, 0].astype(int), uv[:, 1].astype(int)
    aligned, fit_error, held_error, maps = {}, {}, {}, {}
    for key, depth in depths.items():
        samples = depth[row, col].astype(float)
        a, b, inverse = align(samples[fit], z[fit])
        predicted = _apply(samples, a, b, inverse)
        aligned[key] = predicted
        maps[key] = _apply(depth, a, b, inverse)
        fit_error[key], held_error[key] = abs_rel(predicted[fit], z[fit]), abs_rel(predicted[held], z[held])
    weights = {k: 1.0 / max(e, 1e-3) ** 2 for k, e in fit_error.items()}
    median, _ = fuse({k: v[held] for k, v in aligned.items()})
    weighted, _ = fuse({k: v[held] for k, v in aligned.items()}, weights)
    chosen = min(fit_error, key=fit_error.get)
    extra = {}
    if regions is not None:
        fused, best = fuse_by_region(aligned, z, regions[row, col].astype(int), fit, held, weights)
        extra = {"fused_region_error": abs_rel(fused, z[held]), "best_model_per_region": best}
    return {**extra, "models": held_error, "best_model_by_fit": chosen, "best_model_by_fit_error": held_error[chosen],
            "fused_median_error": abs_rel(median, z[held]), "fused_weighted_error": abs_rel(weighted, z[held]),
            "points": len(z), "disagreement_map": fuse(maps, weights)[1]}


# ---------------------------------------------------------------- reference and report
def colmap_rows(name: str) -> list[str]:
    return [line for line in (DATASET / "sparse" / name).read_text().splitlines() if not line.startswith("#")]


def reference_points(photo: Path) -> tuple[np.ndarray, np.ndarray]:
    """(pixel, camera depth) of the COLMAP points observed in this photo, in the photo's own pixel size.

    Read from the text model directly: this dataset keeps 32 of the images, so its point tracks name
    images that are absent and pycolmap refuses the whole model.
    """
    images = colmap_rows("images.txt")
    head, observed = next((images[i].split(), images[i + 1].split()) for i in range(0, len(images), 2)
                          if images[i].split()[-1].lower() == photo.name.lower())
    w, x, y, z_, *translation = map(float, head[1:8])
    third_row = np.array([2 * (x * z_ - w * y), 2 * (y * z_ + w * x), 1 - 2 * (x * x + y * y)])
    camera_width = {c.split()[0]: int(c.split()[2]) for c in colmap_rows("cameras.txt")}[head[8]]
    points = {p.split()[0]: np.array(p.split()[1:4], float) for p in colmap_rows("points3D.txt")}
    width, height = Image.open(photo).size
    scale = width / camera_width
    uv, depths = [], []
    for u, v, point in zip(observed[::3], observed[1::3], observed[2::3]):
        if point not in points:
            continue
        u, v = float(u) * scale, float(v) * scale
        depth = float(third_row @ points[point] + translation[2])
        if depth > 0 and 0 <= u < width and 0 <= v < height:
            uv.append((u, v))
            depths.append(depth)
    return np.array(uv).reshape(-1, 2), np.array(depths)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", type=int, default=32)
    ap.add_argument("--store", type=Path, default=Path.home() / ".reality_engine" / "hypotheses")
    args = ap.parse_args(argv)
    photos = sorted((DATASET / "images").glob("*.[Jj][Pp][Gg]"))[:: max(1, 32 // args.photos)][: args.photos]
    allowed = [m.key for m in hub.MODELS if m.task == "depth" and hub.downloaded(m.key) and (m.commercial or hub.dev_mode())]
    store = HypothesisStore(args.store)
    records, failed = run_branches(store, allowed, photos)
    per_photo, segmenter = {}, []
    for photo in photos:
        uv, z = reference_points(photo)
        if len(z) < _MIN_POINTS or len(records[photo.name]) < 2:
            continue
        regions, names = region_map(store, photo, segmenter)
        depths = {k: store.depth(r) for k, r in records[photo.name].items()}
        runs = [evaluate(depths, uv, z, seed, regions) for seed in _SEEDS]
        result = runs[0]
        disagreement = result.pop("disagreement_map")
        for name in ("best_model_by_fit_error", "fused_median_error", "fused_weighted_error", "fused_region_error"):
            result[name] = float(np.mean([r[name] for r in runs]))
        result["models"] = {k: float(np.mean([r["models"][k] for r in runs])) for k in depths}
        result["best_model_per_region"] = {names[k]: v for k, v in result["best_model_per_region"].items()}
        result["share_of_pixels_disagreeing_over_10pct"] = round(float((disagreement > 0.1).mean()), 4)
        heat = (np.clip(disagreement / 0.3, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(heat).save(store.root / f"disagreement_{photo.stem}.png")
        per_photo[photo.name] = result
    if not per_photo:
        raise SystemExit(f"nothing to score (models: {allowed}, failed: {failed})")

    def mean(name: str, rows: list | None = None) -> float:
        return round(float(np.mean([r[name] for r in (rows if rows is not None else per_photo.values())])), 4)

    # The first run of this module scored every fourth photo; the others had never been scored when the
    # region rule was written, so they are reported on their own as well.
    first_eight = {p.name for p in sorted((DATASET / "images").glob("*.[Jj][Pp][Gg]"))[::4]}
    subsets = {label: {"photos": len(rows), "best_single_chosen_on_fit_points": mean("best_model_by_fit_error", rows),
                       "fused_weighted": mean("fused_weighted_error", rows), "fused_region": mean("fused_region_error", rows)}
               for label, seen in (("scored_before", True), ("never_scored_before", False))
               if (rows := [r for n, r in per_photo.items() if (n in first_eight) is seen])}

    best_single = mean("best_model_by_fit_error")
    summary = {
        "reference": "COLMAP sparse points (multi-view geometry, not surveyed ground truth)",
        "metric": f"median absolute relative depth error on held-out points, averaged over {len(_SEEDS)} splits and over photos",
        "status": "partial" if failed else "complete", "failed_branches": failed, "photos": len(per_photo),
        "models": {k: round(float(np.mean([r["models"][k] for r in per_photo.values() if k in r["models"]])), 4)
                   for k in allowed if k not in failed},
        "best_single_chosen_on_fit_points": best_single,
        "fused_median": mean("fused_median_error"), "fused_weighted": mean("fused_weighted_error"),
        "fusion_beats_best_single": mean("fused_weighted_error") < best_single,
        "fused_region": mean("fused_region_error"), "region_model": _REGION_MODEL,
        "region_fusion_beats_best_single": mean("fused_region_error") < best_single,
        "subsets": subsets,
        "per_photo": per_photo,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_photo"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
