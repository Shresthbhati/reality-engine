/**
 * Pure 2D Floor-Plan projection derived strictly from WorldIR entities and geometries.
 *
 * Uses canonical oriented/concave polygons (`footprint_polygon_xyz_m`, `polygon_xyz_m`,
 * `footprint`) when available, and marks AABB-only fallbacks explicitly (`isBoundingBoxOnly`)
 * so bounding boxes are never mistaken for surveyed room footprints.
 */
import type { Entity, WorldIR } from "@/types/worldir";
import { geometryUnitContext } from "../inspector/entity-facts.ts";
import { curvedWall } from "../viewport/room-shell-model.ts";

export type FloorPlanKind = "room" | "wall" | "door" | "window" | "furniture" | "other";

export interface FloorPlanItem {
  id: string;
  label: string;
  kind: FloorPlanKind;
  /** Oriented or concave 2D XZ polygon vertices. */
  polygon: [number, number][];
  /** True when derived from an AABB rather than a canonical footprint polygon. */
  isBoundingBoxOnly: boolean;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  storeyId: string | null;
  uncertain: boolean;
  confidence: number | null;
}

export interface FloorPlanStorey {
  id: string;
  label: string;
  elevation: number | null;
}

export interface FloorPlanData {
  items: FloorPlanItem[];
  storeys: FloorPlanStorey[];
  bounds: { minX: number; maxX: number; minZ: number; maxZ: number } | null;
  unitLabel: string;
  isMetric: boolean;
  coordinateFrame: string | null;
  /** Entities present in WorldIR (in active storey) that lack any 2D footprint or bounds. */
  unknownFootprintCount: number;
}

export function classifyPlanKind(e: Entity): FloorPlanKind | null {
  const t = String(e.type ?? "").toLowerCase();
  if (t === "building" || t === "storey" || t === "level" || t === "floor_level" || t === "ceiling") {
    return null;
  }
  if (t === "room" || t === "space" || t === "corridor") return "room";
  if (t === "wall") return "wall";
  if (t === "door" || t === "doorway") return "door";
  if (t === "window") return "window";
  if (t === "furniture" || (e.semantic_labels ?? []).some((l) => l.toLowerCase().includes("furniture"))) {
    return "furniture";
  }
  return "other";
}

export function extractXzPolygon(raw: unknown): [number, number][] | null {
  if (!Array.isArray(raw) || raw.length < 3) return null;
  const pts: [number, number][] = [];
  for (const v of raw) {
    if (Array.isArray(v) && v.length >= 3 && typeof v[0] === "number" && typeof v[2] === "number") {
      if (!Number.isFinite(v[0]) || !Number.isFinite(v[2])) return null;
      pts.push([v[0], v[2]]);
    } else if (Array.isArray(v) && v.length === 2 && typeof v[0] === "number" && typeof v[1] === "number") {
      if (!Number.isFinite(v[0]) || !Number.isFinite(v[1])) return null;
      pts.push([v[0], v[1]]);
    } else if (v && typeof v === "object" && "x" in v && "z" in v) {
      const vx = (v as { x: unknown }).x;
      const vz = (v as { z: unknown }).z;
      if (typeof vx === "number" && typeof vz === "number" && Number.isFinite(vx) && Number.isFinite(vz)) {
        pts.push([vx, vz]);
      } else {
        return null;
      }
    } else {
      return null;
    }
  }
  return pts.length >= 3 ? pts : null;
}

/** Plan outline of a curved wall: along the room face, then back along the far face. Null when not curved. */
function arcBand(slab: unknown): [number, number][] | null {
  const wall = curvedWall(slab);
  const thickness = (slab as { thickness_m?: unknown } | undefined)?.thickness_m;
  if (!wall || typeof thickness !== "number" || !Number.isFinite(thickness)) return null;
  const face = (t: number) => wall.steps(0, wall.length).map((s): [number, number] => {
    const p = wall.at(s, t, 0);
    return [p[0], p[2]];
  });
  return [...face(0), ...face(thickness).reverse()];
}

export function buildFloorPlan(
  world: WorldIR | null | undefined,
  activeStoreyId: string | null = null,
): FloorPlanData {
  const unitCtx = geometryUnitContext(null, world);
  const coordinateFrame = world?.coordinate_frame || world?.coordinate_system || null;
  if (!world?.entities) {
    return {
      items: [],
      storeys: [],
      bounds: null,
      unitLabel: unitCtx.unitLabel,
      isMetric: unitCtx.isMetric,
      coordinateFrame,
      unknownFootprintCount: 0,
    };
  }

  const entities = Object.values(world.entities);
  const storeys: FloorPlanStorey[] = entities
    .filter((e) => {
      const t = String(e.type ?? "").toLowerCase();
      return t === "storey" || t === "level" || t === "floor_level";
    })
    .map((s) => {
      const cp = (s.custom_properties ?? {}) as Record<string, unknown>;
      const gid = s.geometry_ids?.[0];
      const geom = gid && world.geometries ? world.geometries[gid] : undefined;
      const elev =
        typeof cp.elevation_m === "number" && Number.isFinite(cp.elevation_m)
          ? cp.elevation_m
          : typeof geom?.bounds_min?.y === "number" && Number.isFinite(geom.bounds_min.y)
          ? geom.bounds_min.y
          : null;
      return { id: s.id, label: s.name || s.id, elevation: elev };
    })
    .sort((a, b) => (a.elevation ?? 0) - (b.elevation ?? 0));
  const storeyIds = new Set(storeys.map((s) => s.id));

  const storeyOfEntity = new Map<string, string>();
  for (const e of entities) {
    if (e.parent_id && storeyIds.has(e.parent_id)) {
      storeyOfEntity.set(e.id, e.parent_id);
    }
  }
  for (const e of entities) {
    if (!storeyOfEntity.has(e.id) && e.parent_id && storeyOfEntity.has(e.parent_id)) {
      storeyOfEntity.set(e.id, storeyOfEntity.get(e.parent_id)!);
    }
  }

  const items: FloorPlanItem[] = [];
  let unknownFootprintCount = 0;
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (const e of entities) {
    const kind = classifyPlanKind(e);
    if (!kind) continue;

    const storeyId = storeyOfEntity.get(e.id) ?? null;
    if (activeStoreyId && activeStoreyId !== "all" && storeyId && storeyId !== activeStoreyId) continue;

    const cp = (e.custom_properties ?? {}) as Record<string, unknown>;
    const poly =
      (kind === "wall" ? arcBand(cp.wall_slab) : null) ??
      extractXzPolygon(cp.footprint_polygon_xyz_m) ??
      extractXzPolygon(cp.polygon_xyz_m) ??
      extractXzPolygon(cp.footprint);

    const gid = e.geometry_ids?.[0];
    const geom = gid && world.geometries ? world.geometries[gid] : undefined;

    let polygon: [number, number][];
    let isBoundingBoxOnly = false;
    let x0: number;
    let x1: number;
    let z0: number;
    let z1: number;

    if (poly) {
      polygon = poly;
      x0 = Math.min(...poly.map((p) => p[0]));
      x1 = Math.max(...poly.map((p) => p[0]));
      z0 = Math.min(...poly.map((p) => p[1]));
      z1 = Math.max(...poly.map((p) => p[1]));
    } else if (geom?.bounds_min && geom?.bounds_max) {
      x0 = Math.min(geom.bounds_min.x, geom.bounds_max.x);
      x1 = Math.max(geom.bounds_min.x, geom.bounds_max.x);
      z0 = Math.min(geom.bounds_min.z, geom.bounds_max.z);
      z1 = Math.max(geom.bounds_min.z, geom.bounds_max.z);
      if (![x0, x1, z0, z1].every(Number.isFinite)) {
        unknownFootprintCount += 1;
        continue;
      }
      isBoundingBoxOnly = true;
      polygon = [
        [x0, z0],
        [x1, z0],
        [x1, z1],
        [x0, z1],
      ];
    } else {
      unknownFootprintCount += 1;
      continue;
    }

    minX = Math.min(minX, x0);
    maxX = Math.max(maxX, x1);
    minZ = Math.min(minZ, z0);
    maxZ = Math.max(maxZ, z1);

    const conf = typeof e.confidence === "number" && Number.isFinite(e.confidence) ? e.confidence : null;
    items.push({
      id: e.id,
      label: e.name || e.id,
      kind,
      polygon,
      isBoundingBoxOnly,
      minX: x0,
      maxX: x1,
      minZ: z0,
      maxZ: z1,
      storeyId,
      uncertain: conf !== null && conf < 0.5,
      confidence: conf,
    });
  }

  const order: Record<FloorPlanKind, number> = { room: 0, furniture: 1, other: 2, wall: 3, door: 4, window: 4 };
  items.sort((a, b) => order[a.kind] - order[b.kind]);

  return {
    items,
    storeys,
    bounds: items.length > 0 ? { minX, maxX, minZ, maxZ } : null,
    unitLabel: unitCtx.unitLabel,
    isMetric: unitCtx.isMetric,
    coordinateFrame,
    unknownFootprintCount,
  };
}
