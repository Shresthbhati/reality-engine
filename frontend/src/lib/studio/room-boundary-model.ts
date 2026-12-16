/**
 * Pure model for the interactive Room Boundary Editor (Workstream C).
 *
 * Maintains an editable local draft polygon without mutating canonical WorldIR,
 * supports vertex insertion/movement/deletion, snapping with explicit tolerances,
 * area/perimeter calculation, and topology validation before backend submission.
 */
import type { Entity } from "@/types/worldir";
import { polygonAreaXZ, validateRoomPolygon, type Point2D, type PolygonValidationResult } from "./polygon-validation.ts";

export interface RoomBoundaryDraft {
  entityId: string;
  elevationY: number;
  original: Point2D[];
  vertices: Point2D[];
  dirty: boolean;
  area: number;
  perimeter: number;
  validation: PolygonValidationResult;
}

export function polygonPerimeterXZ(pts: readonly Point2D[]): number {
  if (pts.length < 2) return 0;
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += Math.hypot(b.x - a.x, b.z - a.z);
  }
  return sum;
}

export function extractRoomBoundaryFromEntity(entity: Entity): { vertices: Point2D[]; elevationY: number } | null {
  const cp = (entity.custom_properties ?? {}) as Record<string, unknown>;
  const raw = cp.footprint_polygon_xyz_m ?? cp.polygon_xyz_m ?? cp.footprint;
  if (!Array.isArray(raw) || raw.length < 3) return null;
  const vertices: Point2D[] = [];
  let elevationY = typeof cp.floor_height_m === "number" && Number.isFinite(cp.floor_height_m) ? cp.floor_height_m : 0;
  let sawY = false;
  for (const v of raw) {
    if (Array.isArray(v) && v.length >= 3 && typeof v[0] === "number" && typeof v[2] === "number") {
      if (!Number.isFinite(v[0]) || !Number.isFinite(v[2])) return null;
      vertices.push({ x: v[0], z: v[2] });
      if (!sawY && typeof v[1] === "number" && Number.isFinite(v[1])) {
        elevationY = v[1];
        sawY = true;
      }
    } else if (v && typeof v === "object" && "x" in v && "z" in v) {
      const vx = (v as { x: unknown }).x;
      const vz = (v as { z: unknown }).z;
      if (typeof vx === "number" && typeof vz === "number" && Number.isFinite(vx) && Number.isFinite(vz)) {
        vertices.push({ x: vx, z: vz });
      } else {
        return null;
      }
    } else {
      return null;
    }
  }
  return vertices.length >= 3 ? { vertices, elevationY } : null;
}

function withMetrics(
  entityId: string,
  elevationY: number,
  original: Point2D[],
  vertices: Point2D[],
): RoomBoundaryDraft {
  const dirty =
    vertices.length !== original.length ||
    vertices.some((v, i) => Math.abs(v.x - original[i].x) > 1e-6 || Math.abs(v.z - original[i].z) > 1e-6);
  return {
    entityId,
    elevationY,
    original,
    vertices,
    dirty,
    area: polygonAreaXZ(vertices),
    perimeter: polygonPerimeterXZ(vertices),
    validation: validateRoomPolygon(vertices),
  };
}

export function createRoomBoundaryDraft(entityId: string, vertices: Point2D[], elevationY = 0): RoomBoundaryDraft {
  const copy = vertices.map((v) => ({ x: v.x, z: v.z }));
  return withMetrics(entityId, elevationY, copy, copy.map((v) => ({ ...v })));
}

export function snapPoint2D(
  pt: Point2D,
  options: { gridStep?: number; snapTargets?: readonly Point2D[]; tolerance?: number } = {},
): Point2D {
  const tol = options.tolerance ?? 0.15;
  if (options.snapTargets) {
    for (const t of options.snapTargets) {
      if (Math.hypot(pt.x - t.x, pt.z - t.z) <= tol) {
        return { x: t.x, z: t.z };
      }
    }
  }
  if (options.gridStep && options.gridStep > 0) {
    return {
      x: Math.round(pt.x / options.gridStep) * options.gridStep,
      z: Math.round(pt.z / options.gridStep) * options.gridStep,
    };
  }
  return pt;
}

export function moveBoundaryVertex(
  draft: RoomBoundaryDraft,
  index: number,
  next: Point2D,
  snapOptions?: { gridStep?: number; tolerance?: number },
): RoomBoundaryDraft {
  if (index < 0 || index >= draft.vertices.length) return draft;
  const others = draft.vertices.filter((_, i) => i !== index);
  const snapped = snapOptions
    ? snapPoint2D(next, { ...snapOptions, snapTargets: others })
    : next;
  const vertices = draft.vertices.map((v, i) => (i === index ? snapped : { ...v }));
  return withMetrics(draft.entityId, draft.elevationY, draft.original, vertices);
}

export function insertBoundaryVertex(draft: RoomBoundaryDraft, edgeIndex: number): RoomBoundaryDraft {
  if (draft.vertices.length < 3 || edgeIndex < 0 || edgeIndex >= draft.vertices.length) return draft;
  const a = draft.vertices[edgeIndex];
  const b = draft.vertices[(edgeIndex + 1) % draft.vertices.length];
  const mid: Point2D = { x: (a.x + b.x) / 2, z: (a.z + b.z) / 2 };
  const vertices = [
    ...draft.vertices.slice(0, edgeIndex + 1),
    mid,
    ...draft.vertices.slice(edgeIndex + 1),
  ];
  return withMetrics(draft.entityId, draft.elevationY, draft.original, vertices);
}

export function deleteBoundaryVertex(draft: RoomBoundaryDraft, index: number): RoomBoundaryDraft {
  if (draft.vertices.length <= 3 || index < 0 || index >= draft.vertices.length) return draft;
  const vertices = draft.vertices.filter((_, i) => i !== index);
  return withMetrics(draft.entityId, draft.elevationY, draft.original, vertices);
}

export function revertRoomBoundaryDraft(draft: RoomBoundaryDraft): RoomBoundaryDraft {
  return withMetrics(
    draft.entityId,
    draft.elevationY,
    draft.original,
    draft.original.map((v) => ({ ...v })),
  );
}

export function buildRoomBoundaryCorrectionPayload(draft: RoomBoundaryDraft): Record<string, unknown> {
  if (!draft.validation.valid) {
    throw new Error(draft.validation.errors[0] || "Invalid room boundary polygon.");
  }
  return {
    footprint_polygon_xyz_m: draft.vertices.map((v) => [
      Number(v.x.toFixed(4)),
      Number(draft.elevationY.toFixed(4)),
      Number(v.z.toFixed(4)),
    ]),
  };
}
