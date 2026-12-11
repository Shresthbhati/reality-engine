/**
 * Pure 2D room boundary polygon topology validator (Phase 2).
 *
 * Checks minimum vertex count, finite coordinates, non-zero area (shoelace),
 * and non-self-intersection before any room boundary correction is submitted.
 */

export interface Point2D {
  x: number;
  z: number;
}

export interface PolygonValidationResult {
  valid: boolean;
  area: number;
  errors: string[];
}

function orient(a: Point2D, b: Point2D, c: Point2D): number {
  return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
}

function onSegment(a: Point2D, b: Point2D, p: Point2D): boolean {
  return (
    p.x >= Math.min(a.x, b.x) - 1e-9 &&
    p.x <= Math.max(a.x, b.x) + 1e-9 &&
    p.z >= Math.min(a.z, b.z) - 1e-9 &&
    p.z <= Math.max(a.z, b.z) + 1e-9
  );
}

function segmentsIntersect(a: Point2D, b: Point2D, c: Point2D, d: Point2D): boolean {
  const o1 = orient(a, b, c);
  const o2 = orient(a, b, d);
  const o3 = orient(c, d, a);
  const o4 = orient(c, d, b);

  if (((o1 > 1e-9 && o2 < -1e-9) || (o1 < -1e-9 && o2 > 1e-9)) &&
      ((o3 > 1e-9 && o4 < -1e-9) || (o3 < -1e-9 && o4 > 1e-9))) {
    return true;
  }
  if (Math.abs(o1) <= 1e-9 && onSegment(a, b, c)) return true;
  if (Math.abs(o2) <= 1e-9 && onSegment(a, b, d)) return true;
  if (Math.abs(o3) <= 1e-9 && onSegment(c, d, a)) return true;
  if (Math.abs(o4) <= 1e-9 && onSegment(c, d, b)) return true;
  return false;
}

export function polygonAreaXZ(pts: readonly Point2D[]): number {
  if (pts.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a.x * b.z - b.x * a.z;
  }
  return Math.abs(sum) / 2;
}

export function validateRoomPolygon(pts: readonly Point2D[]): PolygonValidationResult {
  const errors: string[] = [];
  if (pts.length < 3) {
    errors.push("Room boundary requires at least 3 vertices.");
    return { valid: false, area: 0, errors };
  }
  for (let i = 0; i < pts.length; i++) {
    if (!Number.isFinite(pts[i].x) || !Number.isFinite(pts[i].z)) {
      errors.push(`Vertex ${i + 1} has non-finite coordinates.`);
      return { valid: false, area: 0, errors };
    }
  }
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    if (Math.hypot(b.x - a.x, b.z - a.z) < 1e-4) {
      errors.push(`Edge ${i + 1} has zero length (duplicate adjacent vertex).`);
    }
  }
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue; // adjacent closing edge
      const c = pts[j];
      const d = pts[(j + 1) % n];
      if (segmentsIntersect(a, b, c, d)) {
        errors.push(`Boundary self-intersects between edge ${i + 1} and edge ${j + 1}.`);
        break;
      }
    }
  }
  const area = polygonAreaXZ(pts);
  if (area < 1e-4) {
    errors.push("Room boundary area is degenerate (collinear or zero-area polygon).");
  }
  return { valid: errors.length === 0, area, errors };
}
