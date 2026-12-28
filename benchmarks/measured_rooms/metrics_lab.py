"""Reusable accuracy-lab metrics: distributions, semantics, normals, uncertainty and fusion honesty.

Complements `benchmarks.metrics.geometry` (point clouds, meshes, camera poses, structural
completeness, dimension_errors) rather than duplicating it. Every function returns `None` or a
`BLOCKED` record when its inputs are absent; no missing measurement becomes a zero error.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from benchmarks.metrics import geometry


def _finite_array(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if not len(arr) or not np.isfinite(arr).all():
        raise ValueError(f"{name}: expected a non-empty finite sequence")
    return arr


def error_distribution(errors_m: Sequence[float]) -> dict[str, float | None]:
    """MAE, RMSE, median, P95, signed bias, min and max in metres. `None` when empty."""
    vals = [float(e) for e in errors_m if e is not None and math.isfinite(float(e))]
    if not vals:
        return {"n": 0, "mae_m": None, "rmse_m": None, "median_m": None, "p95_m": None,
                "bias_m": None, "min_m": None, "max_m": None}
    a = np.asarray(vals, float)
    abs_a = np.abs(a)
    return {
        "n": len(vals), "mae_m": float(abs_a.mean()),
        "rmse_m": float(math.sqrt((a ** 2).mean())), "median_m": float(np.median(abs_a)),
        "p95_m": float(np.percentile(abs_a, 95)), "bias_m": float(a.mean()),
        "min_m": float(abs_a.min()), "max_m": float(abs_a.max()),
    }


def semantic_scores(
    pred: Mapping[str, str], gt: Mapping[str, str],
    matches: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Precision/recall/F1/IoU per class plus duplicate, missed and identity-consistency rates.

    ``pred``/``gt`` map entity id -> class label. ``matches`` maps gt_id -> pred_id; when omitted,
    ids are assumed to match by key (identity consistency is then trivially 1.0 and reported as such).
    """
    if not gt:
        return {"status": "BLOCKED", "reason": "no ground-truth semantic entities"}
    mapping = matches if matches is not None else {gid: gid for gid in gt}
    classes = sorted(set(gt.values()) | set(pred.values()))
    per_class: dict[str, dict[str, Any]] = {}
    for cls in classes:
        g = {k for k, v in gt.items() if v == cls}
        p = {k for k, v in pred.items() if v == cls}
        tp = len(g & p) if matches is None else sum(
            1 for gid in g if mapping.get(gid) in p
        )
        precision = tp / len(p) if p else None
        recall = tp / len(g) if g else None
        f1 = (2 * precision * recall / (precision + recall)) if (precision is not None and recall is not None and precision + recall > 0) else (
            0.0 if (precision is not None and recall is not None) else None
        )
        union = len(g) + len(p) - tp
        per_class[cls] = {"precision": precision, "recall": recall, "f1": f1,
                          "iou": tp / union if union > 0 else None,
                          "n_gt": len(g), "n_pred": len(p), "n_matched": tp}
    f1s = [v["f1"] for v in per_class.values() if v["f1"] is not None]
    used_pred = set(mapping.values()) & set(pred)
    duplicates = max(0, len(used_pred) - len(set(mapping.values())))
    identity_hits = sum(1 for gid, pid in mapping.items()
                        if gid in gt and pid in pred and gt[gid] == pred[pid])
    return {
        "status": "OK", "per_class": per_class,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "duplicate_rate": duplicates / len(pred) if pred else None,
        "missed_rate": (len(gt) - identity_hits) / len(gt),
        "identity_consistency": identity_hits / len(gt),
    }


def normal_consistency(
    pred_normals: Sequence[Sequence[float]], gt_normals: Sequence[Sequence[float]],
    *, max_angle_deg: float = 10.0, sign_agnostic: bool = True,
) -> dict[str, Any]:
    """Angle between paired unit surface normals; `BLOCKED` without paired data."""
    if len(pred_normals) != len(gt_normals) or not pred_normals:
        return {"status": "BLOCKED", "reason": "no paired normals of equal length"}
    p = np.asarray(pred_normals, float)
    g = np.asarray(gt_normals, float)
    if p.shape != g.shape or p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or not np.isfinite(g).all():
        return {"status": "BLOCKED", "reason": "normals must be finite (N, 3) arrays of equal shape"}
    pn = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    cos = np.clip(np.abs(np.sum(pn * gn, axis=1)) if sign_agnostic else np.sum(pn * gn, axis=1), -1.0, 1.0)
    angles = np.degrees(np.arccos(cos))
    return {"status": "OK", "n": len(angles), "fraction_within_threshold": float((angles <= max_angle_deg).mean()),
            "mean_deg": float(angles.mean()), "median_deg": float(np.median(angles)),
            "p95_deg": float(np.percentile(angles, 95)), "max_angle_deg": max_angle_deg}


def uncertainty_calibration(
    residuals_m: Sequence[float], stated_sigmas_m: Sequence[float],
    *, provenance_class: str = "measured",
) -> dict[str, Any]:
    """Coverage and standardized-residual diagnostics against measured truth only."""
    if provenance_class != "measured":
        return {"status": "BLOCKED", "reason": f"uncertainty cannot be calibrated against {provenance_class!r} truth"}
    if len(residuals_m) != len(stated_sigmas_m) or not residuals_m:
        return {"status": "BLOCKED", "reason": "no paired residuals and stated sigmas"}
    r = _finite_array(residuals_m, "residuals_m")
    s = _finite_array(stated_sigmas_m, "stated_sigmas_m")
    if (s <= 0).any():
        return {"status": "BLOCKED", "reason": "stated sigmas must be > 0"}
    z = np.abs(r) / s
    return {"status": "OK", "n": len(z),
            "coverage_1sigma": float((z <= 1).mean()), "coverage_2sigma": float((z <= 2).mean()),
            "mean_standardized_abs_residual": float(z.mean()),
            "rms_standardized_residual": float(math.sqrt((z ** 2).mean())),
            "overconfident_fraction": float((z > 2).mean())}


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def fusion_comparison(
    members: Mapping[str, Mapping[str, float]], fused: Mapping[str, float],
    gt_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare every member, the strongest single member, and the fusion against measured truth.

    Also reports pairwise correlation of absolute per-item errors so correlated failure modes are
    visible instead of hidden by an ensemble average. Negative results are preserved.
    """
    per_member = {name: geometry.dimension_errors(pred, gt_items) for name, pred in members.items()}
    fused_res = geometry.dimension_errors(fused, gt_items)
    ok = {k: v for k, v in per_member.items() if v["status"] == "OK"}
    if fused_res["status"] != "OK" or not ok:
        return {"status": "BLOCKED", "reason": "fusion or no member has measured ground truth",
                "members": per_member, "fused": fused_res}
    best_name = min(ok, key=lambda k: ok[k]["rmse_m"])
    best = ok[best_name]
    names = sorted(ok)
    common = [it["name"] for it in gt_items if it.get("provenance_class") == "measured"
              and all(it["name"] in members[n] for n in names) and it["name"] in fused]
    errors = {n: np.array([abs(members[n][k] - it["value_m"])
                           for k in common for it in gt_items if it["name"] == k], float)
              for n in names}
    corr = {f"{a}|{b}": _pearson(errors[a], errors[b])
            for i, a in enumerate(names) for b in names[i + 1:]}
    return {
        "status": "OK", "measured_items": len(common),
        "members": per_member, "fused": fused_res,
        "strongest_single": {"engine": best_name, "rmse_m": best["rmse_m"], "mae_m": best["mae_m"]},
        "fusion_beats_strongest_single_rmse": fused_res["rmse_m"] < best["rmse_m"],
        "fusion_beats_strongest_single_mae": fused_res["mae_m"] < best["mae_m"],
        "rmse_improvement_m": best["rmse_m"] - fused_res["rmse_m"],
        "pairwise_abs_error_correlation": corr,
    }


def evaluate_measured_reference(
    ref: Any, predictions: Mapping[str, float], *,
    stated_sigmas: Mapping[str, float] | None = None,
    predicted_normals: Sequence[Sequence[float]] | None = None,
    gt_normals: Sequence[Sequence[float]] | None = None,
    semantic_pred: Mapping[str, str] | None = None,
    semantic_gt: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """One strict report for a v2 reference: dimensions, distribution, calibration, normals, semantics."""
    if ref.synthetic or not ref.measured_dimensions:
        return {"status": "BLOCKED", "reason": "no measured physical reference (synthetic or estimated values cannot score accuracy)",
                "room_id": ref.room_id, "split": ref.split, "dataset_version": None}
    items = ref.dimension_items(measured_only=True)
    dim = geometry.dimension_errors(predictions, items)
    residuals, sigmas, used = [], [], []
    for m in ref.measured_dimensions:
        key = m.as_dimension_item()["name"]
        if key in predictions:
            residuals.append(predictions[key] - m.value)
            sigmas.append(stated_sigmas.get(key, m.uncertainty) if stated_sigmas else m.uncertainty)
            used.append(key)
    calibration = uncertainty_calibration(residuals, sigmas)
    return {
        "status": dim["status"], "room_id": ref.room_id, "split": ref.split,
        "dataset_version": None, "n_measured": len(items), "n_compared": len(used),
        "dimension_errors": dim, "error_distribution": error_distribution(residuals),
        "uncertainty_calibration": calibration,
        "normal_consistency": normal_consistency(predicted_normals, gt_normals)
        if (predicted_normals is not None and gt_normals is not None) else {"status": "NOT_RUN", "reason": "no normals provided"},
        "semantic_scores": semantic_scores(semantic_pred, semantic_gt)
        if (semantic_pred is not None and semantic_gt is not None) else {"status": "NOT_RUN", "reason": "no semantic labels provided"},
    }
