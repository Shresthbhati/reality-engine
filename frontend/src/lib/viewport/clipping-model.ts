/**
 * Pure Section & Clipping Plane model (Phase 10).
 *
 * Computes Three.js-compatible plane normals and constants from world bounds
 * without mutating any canonical geometry.
 */

export type ClippingAxis = "x" | "y" | "z";

export interface ClippingState {
  axis: ClippingAxis | null;
  /** Normalized position along the world bounds [0, 1]. */
  ratio: number;
  inverted: boolean;
}

export function clampClippingRatio(ratio: number): number {
  if (!Number.isFinite(ratio)) return 0.5;
  return Math.min(1, Math.max(0, ratio));
}

export function computeClippingPlaneParams(
  boundsMin: [number, number, number],
  boundsMax: [number, number, number],
  state: ClippingState,
): { normal: [number, number, number]; constant: number; position: number } | null {
  if (!state.axis) return null;
  const idx = state.axis === "x" ? 0 : state.axis === "y" ? 1 : 2;
  const lo = boundsMin[idx];
  const hi = boundsMax[idx];
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;

  const r = clampClippingRatio(state.ratio);
  const pos = lo + (hi - lo) * r;
  const sign = state.inverted ? 1 : -1;
  const normal: [number, number, number] = [
    state.axis === "x" ? sign : 0,
    state.axis === "y" ? sign : 0,
    state.axis === "z" ? sign : 0,
  ];
  // Three.js Plane: normal . p + constant >= 0 is kept.
  // For sign = -1 (keep <= pos): -p + pos >= 0 => constant = pos.
  // For sign = +1 (keep >= pos): +p - pos >= 0 => constant = -pos.
  const constant = state.inverted ? -pos : pos;
  return { normal, constant, position: pos };
}
