/**
 * Parts Tree & Attributes Parser for Studio Inspector (BUILD_SPEC B18).
 *
 * Enforces:
 * 1. Parts tree derived strictly from `part_of` relationships.
 * 2. Attributes parser where unknown shows "Unknown — not visible in any photo".
 * 3. No value is ever rendered without its basis.
 */

import type { Entity } from "@/types/worldir";

export interface PartTreeNode {
  id: string;
  type: string;
  label: string;
  children: PartTreeNode[];
}

/** The bases the backend writes (perception/detection/attributes.py, user statements), plus "not_recorded" for a
 * value stored without one: it is never upgraded to "visual". */
export type AttributeBasis = "visual" | "ocr" | "visual+ocr" | "conflict" | "user_stated" | "unknown" | "not_recorded";

const KNOWN_BASES: readonly string[] = ["visual", "ocr", "visual+ocr", "user_stated"];

export interface AttributeRow {
  name: string;
  value: string | null;
  displayValue: string;
  basis: AttributeBasis;
  confidence: number | null;
  obsIds: string[];
}

/**
 * Builds a hierarchical tree of parts belonging to the root entity via `part_of` relationships.
 */
export function parsePartsTree(
  rootId: string,
  entities: Record<string, Entity>,
): PartTreeNode[] {
  // Map parent -> list of child entities
  const childrenMap = new Map<string, string[]>();

  for (const [id, entity] of Object.entries(entities)) {
    if (!entity || !entity.relationships) continue;
    for (const rel of entity.relationships) {
      if ((rel.kind === "part_of" || rel.type === "part_of") && rel.target_id) {
        const parentId = rel.target_id;
        if (!childrenMap.has(parentId)) {
          childrenMap.set(parentId, []);
        }
        childrenMap.get(parentId)!.push(id);
      }
    }
  }

  function buildSubTree(parentId: string, visited: Set<string>): PartTreeNode[] {
    const childIds = childrenMap.get(parentId) || [];
    const nodes: PartTreeNode[] = [];

    for (const cid of childIds) {
      if (visited.has(cid)) continue; // prevent cycles
      visited.add(cid);

      const childEntity = entities[cid];
      if (!childEntity) continue;

      const label =
        childEntity.semantic_labels?.[0] ||
        childEntity.custom_properties?.label ||
        childEntity.type;

      nodes.push({
        id: cid,
        type: childEntity.type,
        label: String(label),
        children: buildSubTree(cid, new Set(visited)),
      });
    }

    return nodes;
  }

  return buildSubTree(rootId, new Set([rootId]));
}

/**
 * Parses classified or user-stated attributes of an entity.
 * Unknown or missing values explicitly display "Unknown — not visible in any photo".
 * Every row guarantees an authoritative basis.
 */
export function parseAttributes(entity: Entity | null | undefined): AttributeRow[] {
  if (!entity) return [];

  const entityWithExtra = entity as unknown as { extra_fields?: { attributes?: Record<string, unknown> } };
  const rawAttrs =
    entityWithExtra.extra_fields?.attributes ||
    (entity.custom_properties?.attributes as Record<string, unknown> | undefined) ||
    (entity.custom_properties?.attribute_hypotheses as Record<string, unknown> | undefined) ||
    {};

  const rows: AttributeRow[] = [];

  for (const [name, raw] of Object.entries(rawAttrs)) {
    if (name.startsWith("_") || name === "detail_cells") continue;
    const isObject = typeof raw === "object" && raw !== null && !Array.isArray(raw);
    const data = isObject ? (raw as Record<string, unknown>) : { value: raw };
    // a nested bag with no "value" (e.g. custom_properties) is not an attribute record
    if (isObject && !("value" in data)) continue;

    const val = data.value;
    const isUnknown = val === null || val === undefined || val === "unknown" || val === "" || val === "None";
    const stated = String(data.basis ?? "");
    const basis: AttributeBasis =
      stated === "conflict" ? "conflict"
      : isUnknown ? "unknown"
      : KNOWN_BASES.includes(stated) ? (stated as AttributeBasis)
      : "not_recorded";

    rows.push({
      name,
      value: isUnknown ? null : String(val),
      displayValue: isUnknown
        ? basis === "conflict" ? "Unknown — photo and text disagree" : "Unknown — not visible in any photo"
        : String(val),
      basis,
      confidence: typeof data.p === "number" && !isUnknown ? data.p : null,
      obsIds: Array.isArray(data.obs) ? data.obs.map(String) : [],
    });
  }

  return rows.sort((a, b) => a.name.localeCompare(b.name));
}

/** Same-origin URL of the photo crop behind one observation (apps/api/routes_crops.py). */
export function cropUrl(worldId: string, obsId: string, version?: string): string {
  const query = new URLSearchParams({ obs_id: obsId, ...(version ? { version } : {}) });
  return `/api/worlds/${encodeURIComponent(worldId)}/observation-crop?${query}`;
}
