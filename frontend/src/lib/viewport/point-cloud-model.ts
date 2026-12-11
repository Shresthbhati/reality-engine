/**
 * Pure Point-Cloud Workstation model (Workstream F).
 *
 * Supports point size clamping and elevation/distance-based RGB color buffer
 * generation without assuming every point cloud carries RGB or confidence attributes.
 */

export type PointColorMode = "default" | "height" | "distance";

export const MIN_POINT_SIZE = 0.015;
export const MAX_POINT_SIZE = 0.15;
export const DEFAULT_POINT_SIZE = 0.045;

export function clampPointSize(size: number): number {
  if (!Number.isFinite(size)) return DEFAULT_POINT_SIZE;
  return Math.min(MAX_POINT_SIZE, Math.max(MIN_POINT_SIZE, size));
}

function rampColor(t: number): [number, number, number] {
  const c = Math.min(1, Math.max(0, t));
  // Cool-to-warm perceptual ramp: slate-blue -> cyan -> amber
  if (c < 0.5) {
    const k = c * 2;
    return [0.22 + 0.05 * k, 0.45 + 0.4 * k, 0.85 - 0.1 * k];
  }
  const k = (c - 0.5) * 2;
  return [0.27 + 0.68 * k, 0.85 - 0.25 * k, 0.75 - 0.65 * k];
}

export function computePointCloudColors(
  positions: Float32Array,
  mode: PointColorMode,
  origin: [number, number, number] = [0, 0, 0],
): Float32Array {
  const n = Math.floor(positions.length / 3);
  const colors = new Float32Array(n * 3);
  if (n === 0) return colors;

  if (mode === "default") {
    for (let i = 0; i < n; i++) {
      colors[i * 3] = 0.72;
      colors[i * 3 + 1] = 0.78;
      colors[i * 3 + 2] = 0.84;
    }
    return colors;
  }

  if (mode === "height") {
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      const y = positions[i * 3 + 1];
      if (!Number.isFinite(y)) continue;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const span = maxY > minY ? maxY - minY : 1;
    for (let i = 0; i < n; i++) {
      const y = positions[i * 3 + 1];
      const t = Number.isFinite(y) ? (y - minY) / span : 0.5;
      const [r, g, b] = rampColor(t);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    return colors;
  }

  // distance from origin
  let maxD = 0;
  const dists = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const dx = positions[i * 3] - origin[0];
    const dy = positions[i * 3 + 1] - origin[1];
    const dz = positions[i * 3 + 2] - origin[2];
    const d = Math.hypot(dx, dy, dz);
    dists[i] = Number.isFinite(d) ? d : 0;
    if (dists[i] > maxD) maxD = dists[i];
  }
  const span = maxD > 0 ? maxD : 1;
  for (let i = 0; i < n; i++) {
    const [r, g, b] = rampColor(dists[i] / span);
    colors[i * 3] = r;
    colors[i * 3 + 1] = g;
    colors[i * 3 + 2] = b;
  }
  return colors;
}
