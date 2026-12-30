/**
 * Pure 2D section/elevation projection derived strictly from WorldIR entity bounds.
 *
 * Complements FloorPlanView (horizontal plan) with vertical section and elevation views.
 * No geometry is synthesized: an entity only appears when its canonical bounding box
 * intersects the section plane, drawn from its actual measured bounds.
 */

import type { Entity, Geometry, WorldIR } from "@/types/worldir";
import { geometryUnitContext } from "../inspector/entity-facts.ts";

export type SectionDirection = "front" | "back" | "left" | "right";

export interface SectionItem {
  id: string;
  label: string;
  type: string;
  /** 2D polygon in the section plane (metres). */
  polygon: [number, number][];
  minA: number;
  maxA: number;
  minB: number;
  maxB: number;
  storeyId: string | null;
  uncertain: boolean;
  confidence: number | null;
  /** True when derived from an AABB rather than a canonical footprint. */
  isBoundingBoxOnly: boolean;
}

export interface SectionData {
  items: SectionItem[];
  bounds: { minA: number; maxA: number; minB: number; maxB: number } | null;
  unitLabel: string;
  isMetric: boolean;
  plane: { axis: "x" | "y" | "z"; position: number; thickness: number };
  direction: SectionDirection;
}

function entityBounds(
  e: Entity,
  geometries: Record<string, Geometry> | undefined,
): { min: [number, number, number]; max: [number, number, number] } | null {
  const gid = e.geometry_ids?.[0];
  const g = gid && geometries ? geometries[gid] : undefined;
  if (g?.bounds_min && g?.bounds_max) {
    return {
      min: [g.bounds_min.x, g.bounds_min.y, g.bounds_min.z],
      max: [g.bounds_max.x, g.bounds_max.y, g.bounds_max.z],
    };
  }
  return null;
}

function intersectsPlane(min: [number, number, number], max: [number, number, number], axis: "x" | "y" | "z", position: number, thickness: number): boolean {
  const idx = axis === "x" ? 0 : axis === "y" ? 1 : 2;
  const half = thickness / 2;
  return min[idx] <= position + half && max[idx] >= position - half;
}

function projectToPlane(
  min: [number, number, number],
  max: [number, number, number],
  axis: "x" | "y" | "z",
): [number, number][] {
  // The two remaining axes form the section plane.
  let aIdx: number, bIdx: number;
  if (axis === "x") { aIdx = 1; bIdx = 2; } // YZ plane
  else if (axis === "y") { aIdx = 0; bIdx = 2; } // XZ plane
  else { aIdx = 0; bIdx = 1; } // XY plane

  const a0 = min[aIdx], a1 = max[aIdx];
  const b0 = min[bIdx], b1 = max[bIdx];
  return [
    [a0, b0],
    [a1, b0],
    [a1, b1],
    [a0, b1],
  ];
}

export function buildSectionElevation(
  world: WorldIR | null | undefined,
  direction: SectionDirection = "front",
): SectionData {
  const unitCtx = geometryUnitContext(null, world);
  const unitLabel = unitCtx.unitLabel;
  const isMetric = unitCtx.isMetric;

  const items: SectionItem[] = [];
  let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;

  // Map direction to projection plane (the plane the viewer looks onto).
  let axis: "x" | "y" | "z";
  let flip = false;
  switch (direction) {
    case "front": axis = "z"; flip = true; break;  // look from -Z toward +Z, project XY
    case "back": axis = "z"; flip = false; break;  // look from +Z toward -Z
    case "left": axis = "x"; flip = true; break;   // look from -X toward +X, project YZ
    case "right": axis = "x"; flip = false; break; // look from +X toward -X
  }

  if (!world?.entities) {
    return {
      items: [],
      bounds: null,
      unitLabel,
      isMetric,
      plane: { axis, position: 0, thickness: 0 },
      direction,
    };
  }

  const geometries = world.geometries ?? {};
  for (const e of Object.values(world.entities)) {
    const bounds = entityBounds(e, geometries);
    if (!bounds) continue;

    // Elevation is a silhouette projection: every entity with bounds projects.
    const poly = projectToPlane(bounds.min, bounds.max, axis);

    let a0 = poly[0][0], a1 = poly[0][0], b0 = poly[0][1], b1 = poly[0][1];
    for (const p of poly) {
      a0 = Math.min(a0, p[0]); a1 = Math.max(a1, p[0]);
      b0 = Math.min(b0, p[1]); b1 = Math.max(b1, p[1]);
    }
    if (flip) {
      const t = a0; a0 = -a1; a1 = -t;
    }

    minA = Math.min(minA, a0); maxA = Math.max(maxA, a1);
    minB = Math.min(minB, b0); maxB = Math.max(maxB, b1);

    const conf = typeof e.confidence === "number" && Number.isFinite(e.confidence) ? e.confidence : null;
    items.push({
      id: e.id,
      label: e.name || e.id,
      type: e.type,
      polygon: poly,
      minA: a0, maxA: a1, minB: b0, maxB: b1,
      storeyId: e.parent_id ?? null,
      uncertain: conf !== null && conf < 0.5,
      confidence: conf,
      isBoundingBoxOnly: true,
    });
  }

  return {
    items,
    bounds: items.length > 0 ? { minA, maxA, minB, maxB } : null,
    unitLabel,
    isMetric,
    plane: { axis, position: 0, thickness: 0 },
    direction,
  };
}

export function buildSectionCut(
  world: WorldIR | null | undefined,
  axis: "x" | "y" | "z",
  position: number,
  thickness: number = 0.1,
): SectionData {
  const unitCtx = geometryUnitContext(null, world);
  const unitLabel = unitCtx.unitLabel;
  const isMetric = unitCtx.isMetric;

  const items: SectionItem[] = [];
  let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;

  if (!world?.entities) {
    return {
      items: [],
      bounds: null,
      unitLabel,
      isMetric,
      plane: { axis, position, thickness },
      direction: "front",
    };
  }

  const geometries = world.geometries ?? {};
  for (const e of Object.values(world.entities)) {
    const bounds = entityBounds(e, geometries);
    if (!bounds) continue;
    if (!intersectsPlane(bounds.min, bounds.max, axis, position, thickness)) continue;

    // Cross-section: intersection of entity bounds with the cut plane.
    // The plane position collapses the cut axis; the other two axes form the section.
    let aIdx: number, bIdx: number;
    if (axis === "x") { aIdx = 1; bIdx = 2; } // YZ
    else if (axis === "y") { aIdx = 0; bIdx = 2; } // XZ
    else { aIdx = 0; bIdx = 1; } // XY

    const a0 = bounds.min[aIdx], a1 = bounds.max[aIdx];
    const b0 = bounds.min[bIdx], b1 = bounds.max[bIdx];
    const poly: [number, number][] = [[a0, b0], [a1, b0], [a1, b1], [a0, b1]];

    minA = Math.min(minA, a0); maxA = Math.max(maxA, a1);
    minB = Math.min(minB, b0); maxB = Math.max(maxB, b1);

    const conf = typeof e.confidence === "number" && Number.isFinite(e.confidence) ? e.confidence : null;
    items.push({
      id: e.id,
      label: e.name || e.id,
      type: e.type,
      polygon: poly,
      minA: a0, maxA: a1, minB: b0, maxB: b1,
      storeyId: e.parent_id ?? null,
      uncertain: conf !== null && conf < 0.5,
      confidence: conf,
      isBoundingBoxOnly: true,
    });
  }

  return {
    items,
    bounds: items.length > 0 ? { minA, maxA, minB, maxB } : null,
    unitLabel,
    isMetric,
    plane: { axis, position, thickness },
    direction: "front",
  };
}
