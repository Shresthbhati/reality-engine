/**
 * Entity Representation Manager model (Workstream K).
 *
 * Enumerates every geometry representation associated with an entity
 * (Canonical Footprint, Triangle Mesh, Point Cloud, Bounding Box) while
 * preserving geometry identity, units, metric status, and provenance.
 * Never silently substitutes one representation for another.
 */
import type { Entity, Geometry, WorldIR } from "@/types/worldir";
import { geometryUnitContext } from "../inspector/entity-facts.ts";

export type RepresentationKind = "footprint" | "mesh" | "point_cloud" | "bbox" | "tsdf" | "splat";

export interface EntityRepresentation {
  kind: RepresentationKind;
  label: string;
  available: boolean;
  geometryId: string | null;
  coordinateFrame: string | null;
  lengthUnits: string | null;
  isMetric: boolean | null;
  provenance: string | null;
  confidence: number | null;
  summary: string;
  unavailableReason?: string;
}

export function listEntityRepresentations(
  entity: Entity | null | undefined,
  world: WorldIR | null | undefined,
): EntityRepresentation[] {
  if (!entity) return [];
  const cp = (entity.custom_properties ?? {}) as Record<string, unknown>;
  const frame = world?.coordinate_frame || world?.coordinate_system || null;
  const geomIds = entity.geometry_ids ?? [];
  const geoms: Geometry[] = geomIds
    .map((id) => world?.geometries?.[id])
    .filter((g): g is Geometry => Boolean(g));

  const out: EntityRepresentation[] = [];

  // 1. Canonical Footprint
  const poly = cp.footprint_polygon_xyz_m ?? cp.polygon_xyz_m ?? cp.footprint;
  const hasFootprint = Array.isArray(poly) && poly.length >= 3;
  const worldUnit = geometryUnitContext(null, world);
  out.push({
    kind: "footprint",
    label: "Canonical Footprint",
    available: hasFootprint,
    geometryId: null,
    coordinateFrame: frame,
    lengthUnits: worldUnit.lengthUnits,
    isMetric: worldUnit.isMetric,
    provenance: entity.provenance ?? null,
    confidence: typeof entity.confidence === "number" ? entity.confidence : null,
    summary: hasFootprint ? `${poly.length}-vertex polygon` : "Unavailable",
    unavailableReason: hasFootprint ? undefined : "No footprint polygon recorded on entity",
  });

  // 2. Triangle Mesh
  const meshGeom = geoms.find((g) => g.type.toLowerCase().includes("mesh") || (g.triangle_count ?? 0) > 0);
  if (meshGeom) {
    const u = geometryUnitContext(meshGeom, world);
    out.push({
      kind: "mesh",
      label: "Triangle Mesh",
      available: true,
      geometryId: meshGeom.id,
      coordinateFrame: frame,
      lengthUnits: u.lengthUnits,
      isMetric: u.isMetric,
      provenance: meshGeom.provenance ?? entity.provenance ?? null,
      confidence: typeof meshGeom.confidence === "number" ? meshGeom.confidence : (entity.confidence ?? null),
      summary: `${meshGeom.vertex_count?.toLocaleString() ?? "?"} verts · ${meshGeom.triangle_count?.toLocaleString() ?? "?"} tris`,
    });
  } else {
    out.push({
      kind: "mesh",
      label: "Triangle Mesh",
      available: false,
      geometryId: null,
      coordinateFrame: frame,
      lengthUnits: null,
      isMetric: null,
      provenance: null,
      confidence: null,
      summary: "Unavailable",
      unavailableReason: "No mesh geometry linked to this entity",
    });
  }

  // 3. Point Cloud
  const pcGeom = geoms.find((g) => g.type.toLowerCase().includes("point"));
  if (pcGeom) {
    const u = geometryUnitContext(pcGeom, world);
    out.push({
      kind: "point_cloud",
      label: "Point Cloud",
      available: true,
      geometryId: pcGeom.id,
      coordinateFrame: frame,
      lengthUnits: u.lengthUnits,
      isMetric: u.isMetric,
      provenance: pcGeom.provenance ?? entity.provenance ?? null,
      confidence: typeof pcGeom.confidence === "number" ? pcGeom.confidence : (entity.confidence ?? null),
      summary: `${pcGeom.vertex_count?.toLocaleString() ?? "?"} points`,
    });
  }

  // 4. Bounding Box
  const bboxGeom = geoms.find((g) => Boolean(g.bounds_min && g.bounds_max));
  if (bboxGeom) {
    const u = geometryUnitContext(bboxGeom, world);
    out.push({
      kind: "bbox",
      label: "Bounding Box (AABB)",
      available: true,
      geometryId: bboxGeom.id,
      coordinateFrame: frame,
      lengthUnits: u.lengthUnits,
      isMetric: u.isMetric,
      provenance: bboxGeom.provenance ?? entity.provenance ?? null,
      confidence: typeof bboxGeom.confidence === "number" ? bboxGeom.confidence : (entity.confidence ?? null),
      summary: `${u.lengthUnits}${u.isMetric ? "" : " (non-metric)"}`,
    });
  } else {
    out.push({
      kind: "bbox",
      label: "Bounding Box (AABB)",
      available: false,
      geometryId: null,
      coordinateFrame: frame,
      lengthUnits: null,
      isMetric: null,
      provenance: null,
      confidence: null,
      summary: "Unavailable",
      unavailableReason: "No bounding volume recorded",
    });
  }

  return out;
}
