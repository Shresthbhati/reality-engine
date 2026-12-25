/**
 * Pure Version Diff Categorizer (Workstream J).
 *
 * Classifies real WorldDiffDto entity/geometry diffs into semantic categories:
 * classification, relationships, confidence, provenance, geometry, and attributes.
 * Never infers geometry changes from timestamps or metadata alone.
 */
import type { EntityDiffDto, WorldDiffDto } from "@/lib/api/types";

export type DiffCategory =
  | "all"
  | "classification"
  | "relationships"
  | "confidence"
  | "provenance"
  | "geometry";

export interface DiffCategoryCounts {
  all: number;
  classification: number;
  relationships: number;
  confidence: number;
  provenance: number;
  geometry: number;
}

const REL_FIELDS = new Set(["relationships", "parent_id", "host_wall_id", "boundary_element_ids", "connected_room_ids", "connected_level_ids"]);
const CLASS_FIELDS = new Set(["type", "semantic_labels", "name"]);
const CONF_FIELDS = new Set(["confidence", "uncertainty"]);
const PROV_FIELDS = new Set(["provenance", "observations"]);
const GEOM_FIELDS = new Set(["transform", "geometry_ids", "footprint_polygon_xyz_m", "polygon_xyz_m"]);

export function entityDiffCategories(d: EntityDiffDto): Set<DiffCategory> {
  const cats = new Set<DiffCategory>(["all"]);
  for (const c of d.changes) {
    const raw = c.field.toLowerCase();
    const f = raw.startsWith("custom_properties.") ? raw.slice("custom_properties.".length) : raw;
    if (CLASS_FIELDS.has(f)) cats.add("classification");
    if (REL_FIELDS.has(f)) cats.add("relationships");
    if (CONF_FIELDS.has(f)) cats.add("confidence");
    if (PROV_FIELDS.has(f)) cats.add("provenance");
    if (GEOM_FIELDS.has(f)) cats.add("geometry");
  }
  return cats;
}

export function summarizeDiffCategories(diff: WorldDiffDto | null | undefined): DiffCategoryCounts {
  const counts: DiffCategoryCounts = {
    all: 0,
    classification: 0,
    relationships: 0,
    confidence: 0,
    provenance: 0,
    geometry: 0,
  };
  if (!diff) return counts;
  counts.all = (diff.entity_diffs?.length ?? 0) + (diff.geometry_diffs?.length ?? 0);
  counts.geometry = diff.geometry_diffs?.length ?? 0;

  for (const d of diff.entity_diffs ?? []) {
    const cats = entityDiffCategories(d);
    if (cats.has("classification")) counts.classification++;
    if (cats.has("relationships")) counts.relationships++;
    if (cats.has("confidence")) counts.confidence++;
    if (cats.has("provenance")) counts.provenance++;
    if (cats.has("geometry")) counts.geometry++;
  }
  return counts;
}

export function filterEntityDiffsByCategory(
  diffs: readonly EntityDiffDto[],
  category: DiffCategory,
): EntityDiffDto[] {
  if (category === "all") return [...diffs];
  return diffs.filter((d) => entityDiffCategories(d).has(category));
}
