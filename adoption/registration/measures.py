"""Pure numpy/scipy measurements of how well two point clouds agree under a transform.

Nothing here assumes or defaults a figure: each function returns a measured value plus the tolerance it
was measured at, or an explicit "unmeasurable" (``value is None`` with a ``reason``). Everything is
deterministic (no randomness) and memory is O(N) (KD-trees; never an N x M array).

Definitions (A is a 4x4 homogeneous transform mapping source coordinates into the target frame; for a
Sim(3) the scale is baked into the linear part):

* tolerance ``tol`` = TOL_SPACING_FACTOR x the larger of the two clouds' median nearest-neighbour spacing.
  It is derived from the data, so it scales with point density and units, and it is recorded.
* overlap (source in target) = fraction of source points whose aligned position has a target point within
  ``tol``; (target in source) is the symmetric quantity. ``ratio`` = min of the two (conservative).
* geometric inlier fraction = (mutual nearest-neighbour pairs within tol) / (source points with ANY target
  point within tol). This is a GEOMETRIC consistency measure, not a feature-match inlier ratio.
* scale = Umeyama Sim(3) scale over mutual-NN inlier correspondences, with the OLS standard error
  sqrt(SSR / (3n - 7) / sum|x - mean(x)|^2) (7 = Sim(3) parameters).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

TOL_SPACING_FACTOR = 3.0
MIN_CORRESPONDENCES = 30
MIN_EIGEN_RATIO = 1e-3  # smallest/largest eigenvalue of a correspondence set's covariance; below = coplanar/collinear
REFINE_MAX_POINTS = 5000
#: 80 was too small for real South Building clouds (converged at iteration 94 with the same 1e-7 settling test);
#: the budget is only raised, never the convergence criterion.
REFINE_MAX_ITERS = 200
REFINE_GATE_FRACTIONS = (0.25, 0.1, 0.04)  # initial correspondence gates, as fractions of the target bounding-box diagonal
REFINE_GATE_DECAY = 0.85


@dataclass(frozen=True)
class Overlap:
    source_in_target: float
    target_in_source: float
    ratio: float  # min(source_in_target, target_in_source)
    tolerance: float
    tolerance_basis: str


@dataclass(frozen=True)
class ScaleEstimate:
    """``value is None`` means unmeasurable; ``reason`` says why. Never a 1.0 fallback."""

    value: float | None
    std_error: float | None
    residual_rmse: float | None
    correspondences: int
    conditioning: float | None  # min(smallest/largest covariance eigenvalue) over source and target sets
    reason: str | None = None


def apply_transform(points: np.ndarray, a: np.ndarray) -> np.ndarray:
    return points @ a[:3, :3].T + a[:3, 3]


def _spacing(points: np.ndarray) -> float | None:
    d = cKDTree(points).query(points, k=2)[0][:, 1]
    d = d[d > 0]
    return float(np.median(d)) if d.size else None


def derive_tolerance(source: np.ndarray, target: np.ndarray) -> tuple[float, str] | None:
    """(tol, basis) from the data, or None when both clouds are fully degenerate (all points coincide)."""
    s, t = _spacing(source), _spacing(target)
    if s is None and t is None:
        return None
    sp = max(x for x in (s, t) if x is not None)
    return TOL_SPACING_FACTOR * sp, (
        f"{TOL_SPACING_FACTOR}x max(median NN spacing: source={s}, target={t})"
    )


@dataclass(frozen=True)
class _Match:
    d_st: np.ndarray  # per source point: distance to nearest target point
    j: np.ndarray  # ... and that target point's index
    d_ts: np.ndarray  # per target point: distance to nearest (aligned) source point
    i: np.ndarray  # ... and that source point's index


def _match(source: np.ndarray, target: np.ndarray, a: np.ndarray) -> _Match:
    aligned = apply_transform(source, a)
    d_st, j = cKDTree(target).query(aligned)
    d_ts, i = cKDTree(aligned).query(target)
    return _Match(d_st, j, d_ts, i)


def geometric_overlap_ratio(source: np.ndarray, target: np.ndarray, a: np.ndarray, tol: float, basis: str = "caller") -> Overlap:
    m = _match(source, target, a)
    s_in_t, t_in_s = float(np.mean(m.d_st <= tol)), float(np.mean(m.d_ts <= tol))
    return Overlap(s_in_t, t_in_s, min(s_in_t, t_in_s), tol, basis)


def mutual_correspondences(source: np.ndarray, target: np.ndarray, a: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (source_idx, target_idx) that are each other's nearest neighbour and within tol."""
    m = _match(source, target, a)
    idx = np.arange(len(source))
    ok = (m.d_st <= tol) & (m.i[m.j] == idx)
    return idx[ok], m.j[ok]


def geometric_inlier_fraction(source: np.ndarray, target: np.ndarray, a: np.ndarray, tol: float) -> float | None:
    """Mutual-NN pairs / matched source points; None when no source point lies within tol of the target."""
    m = _match(source, target, a)
    matched = m.d_st <= tol
    if not matched.any():
        return None
    mutual = matched & (m.i[m.j] == np.arange(len(source)))
    return float(mutual.sum() / matched.sum())


def _eigen_ratio(x: np.ndarray) -> float:
    xc = x - x.mean(axis=0)
    w = np.linalg.eigvalsh(xc.T @ xc / len(x))
    return float(w[0] / w[-1]) if w[-1] > 0 else 0.0


def _umeyama(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares (s, R, t) with y ~ s R x + t (Umeyama 1991)."""
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    var_x = float((xc**2).sum() / len(x))
    u, d, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1.0
    r = u @ np.diag(sign) @ vt
    s = float((d * sign).sum() / var_x)
    return s, r, my - s * (r @ mx)


def estimate_scale(source: np.ndarray, target: np.ndarray, src_idx: np.ndarray, tgt_idx: np.ndarray) -> ScaleEstimate:
    n = int(len(src_idx))
    if n < MIN_CORRESPONDENCES:
        return ScaleEstimate(None, None, None, n, None, f"only {n} correspondences; need >= {MIN_CORRESPONDENCES}")
    x, y = source[src_idx], target[tgt_idx]
    cond = min(_eigen_ratio(x), _eigen_ratio(y))
    if cond < MIN_EIGEN_RATIO:
        return ScaleEstimate(None, None, None, n, cond, f"degenerate correspondences (coplanar/collinear): conditioning {cond:.3g} < {MIN_EIGEN_RATIO}")
    s, r, t = _umeyama(x, y)
    if not np.isfinite(s) or s <= 0:
        return ScaleEstimate(None, None, None, n, cond, "Umeyama produced a non-positive scale")
    ssr = float(((y - (s * x @ r.T + t)) ** 2).sum())
    sxx = float(((x - x.mean(axis=0)) ** 2).sum())
    return ScaleEstimate(s, float(np.sqrt(ssr / (3 * n - 7) / sxx)), float(np.sqrt(ssr / n)), n, cond)


def _refine_once(source: np.ndarray, target: np.ndarray, tree: cKDTree, a0: np.ndarray, tol: float, gate_fraction: float) -> np.ndarray | None:
    """Annealed mutual-NN Sim(3) ICP from ``a0``; None if it did not converge (too few correspondences,
    non-finite, or iteration budget exhausted)."""
    src = source[np.linspace(0, len(source) - 1, min(len(source), REFINE_MAX_POINTS)).astype(np.int64)]
    diag = float(np.linalg.norm(target.max(axis=0) - target.min(axis=0)))
    lin = a0[:3, :3]
    s = float(np.cbrt(np.linalg.det(lin)))
    r, t = lin / s, a0[:3, 3].copy()
    gate = max(tol, gate_fraction * diag)
    for _ in range(REFINE_MAX_ITERS):
        aligned = src @ (s * r).T + t
        d, j = tree.query(aligned)
        idx = np.flatnonzero(d <= gate)
        if idx.size:
            idx = idx[cKDTree(aligned).query(target[j[idx]])[1] == idx]  # mutual only
        if idx.size < MIN_CORRESPONDENCES:
            return None
        s2, r2, t2 = _umeyama(src[idx], target[j[idx]])
        if not np.isfinite(s2) or s2 <= 0:
            return None
        settled = abs(s2 - s) < 1e-7 * s and np.linalg.norm(t2 - t) < 1e-7 * diag and np.linalg.norm(r2 - r) < 1e-7
        s, r, t = s2, r2, t2
        if gate <= tol * (1 + 1e-9) and settled:
            a = np.eye(4)
            a[:3, :3], a[:3, 3] = s * r, t
            return a
        gate = max(tol, gate * REFINE_GATE_DECAY)
    return None


def _moment_start(source: np.ndarray, target: np.ndarray, a0: np.ndarray) -> np.ndarray | None:
    """a0 rescaled about the source centroid by the ratio of the clouds' RMS spread (the solver's image of
    that centroid is kept). Only a start hypothesis: partial overlap makes the ratio approximate."""
    spread_s = float(np.sqrt(((source - source.mean(axis=0)) ** 2).sum(axis=1).mean()))
    spread_t = float(np.sqrt(((target - target.mean(axis=0)) ** 2).sum(axis=1).mean()))
    if spread_s <= 0 or spread_t <= 0:
        return None
    k = spread_t / spread_s
    c = source.mean(axis=0)
    a = a0.copy()
    a[:3, :3] = k * a0[:3, :3]
    a[:3, 3] = a0[:3, :3] @ c + a0[:3, 3] - a[:3, :3] @ c
    return a


def refine_sim3(source: np.ndarray, target: np.ndarray, a0: np.ndarray, tol: float) -> tuple[np.ndarray, Overlap] | None:
    """Sim(3) pose refined from the solver's rigid pose ``a0``. ICP can settle in a wrong basin, so it is run
    from the solver pose and a moment-rescaled pose, each at several start gates; the converged pose with the
    greatest measured overlap wins. None when no start converges: scale is then unmeasurable (never defaulted)."""
    starts = [a0] + [a for a in (_moment_start(source, target, a0),) if a is not None]
    best: tuple[np.ndarray, Overlap] | None = None
    tree = cKDTree(target)
    for start in starts:
        for frac in REFINE_GATE_FRACTIONS:
            a = _refine_once(source, target, tree, start, tol, frac)
            if a is None:
                continue
            ov = geometric_overlap_ratio(source, target, a, tol)
            if best is None or ov.ratio > best[1].ratio:
                best = (a, ov)
    return best
