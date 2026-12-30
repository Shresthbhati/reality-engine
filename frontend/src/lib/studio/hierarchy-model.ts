/**
 * Pure hierarchical world model derived strictly from WorldIR entity `parent_id`
 * relationships and entity `type`.
 *
 * Builds a ROOM → FLOOR → BUILDING → PARCEL → BLOCK → NEIGHBOURHOOD → LOCALITY → CITY
 * style navigation tree without inventing levels: nodes exist only where WorldIR
 * entities and their parent links exist. Entities with no parent are forest roots.
 */

import type { Entity, WorldIR } from "@/types/worldir";

export type HierarchyLevel =
  | "city"
  | "locality"
  | "neighbourhood"
  | "block"
  | "parcel"
  | "building"
  | "floor"
  | "room"
  | "element"
  | "other";

export interface HierarchyNode {
  id: string;
  label: string;
  type: string;
  level: HierarchyLevel;
  parentId: string | null;
  children: HierarchyNode[];
  /** Bounding box in metres, when geometry exists. */
  bounds: { min: [number, number, number]; max: [number, number, number] } | null;
  confidence: number | null;
  provenance: string | null;
  uncertain: boolean;
  visible: boolean;
  isolated: boolean;
  selected: boolean;
  /** Evidence observation count (links to source imagery/point clouds). */
  evidenceCount: number;
}

export interface HierarchyData {
  roots: HierarchyNode[];
  byId: Map<string, HierarchyNode>;
  levels: Record<HierarchyLevel, HierarchyNode[]>;
  totalEntities: number;
}

const LEVEL_BY_TYPE: Record<string, HierarchyLevel> = {
  city: "city",
  locality: "locality",
  neighbourhood: "neighbourhood",
  block: "block",
  parcel: "parcel",
  building: "building",
  storey: "floor",
  floor_level: "floor",
  floor: "floor",
  level: "floor",
  room: "room",
  space: "room",
  corridor: "room",
  wall: "element",
  ceiling: "element",
  roof: "element",
  door: "element",
  window: "element",
  column: "element",
  beam: "element",
  stairs: "element",
  stair: "element",
  object: "element",
  furniture: "element",
};

function classifyLevel(type: string, depth: number): HierarchyLevel {
  const t = String(type ?? "").toLowerCase();
  const mapped = LEVEL_BY_TYPE[t];
  if (mapped) return mapped;
  // Fall back to tree depth for unknown types.
  if (depth <= 1) return "city";
  if (depth <= 2) return "building";
  if (depth <= 3) return "floor";
  if (depth <= 4) return "room";
  return "element";
}

function entityBounds(
  e: Entity,
  geometries: Record<string, { bounds_min?: { x: number; y: number; z: number }; bounds_max?: { x: number; y: number; z: number } } | undefined> | undefined,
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

export function buildWorldHierarchy(world: WorldIR | null | undefined): HierarchyData {
  const byId = new Map<string, HierarchyNode>();
  const levels: Record<HierarchyLevel, HierarchyNode[]> = {
    city: [], locality: [], neighbourhood: [], block: [], parcel: [], building: [], floor: [], room: [], element: [], other: [],
  };
  const childrenOf = new Map<string, string[]>();

  if (!world?.entities) {
    return { roots: [], byId, levels, totalEntities: 0 };
  }

  const entities = Object.values(world.entities);
  const geometries = world.geometries ?? {};

  // First pass: create all nodes.
  for (const e of entities) {
    const bounds = entityBounds(e, geometries);
    const conf = typeof e.confidence === "number" && Number.isFinite(e.confidence) ? e.confidence : null;
    const prov = e.provenance ?? null;
    const obsCount = (e.observations?.length ?? 0);
    const node: HierarchyNode = {
      id: e.id,
      label: e.name || e.id,
      type: e.type,
      level: "other",
      parentId: e.parent_id ?? null,
      children: [],
      bounds,
      confidence: conf,
      provenance: prov,
      uncertain: conf !== null && conf < 0.5,
      visible: true,
      isolated: false,
      selected: false,
      evidenceCount: obsCount,
    };
    byId.set(e.id, node);
    const p = e.parent_id ?? "";
    if (!childrenOf.has(p)) childrenOf.set(p, []);
    childrenOf.get(p)!.push(e.id);
  }

  // Second pass: assign levels by type + depth, link children.
  const visited = new Set<string>();
  const assign = (id: string, depth: number): HierarchyLevel => {
    if (visited.has(id)) return byId.get(id)!.level;
    visited.add(id);
    const node = byId.get(id)!;
    const typeLevel = classifyLevel(node.type, depth);
    node.level = typeLevel;
    levels[typeLevel].push(node);
    const kids = childrenOf.get(id) ?? [];
    for (const kidId of kids) {
      assign(kidId, depth + 1);
      node.children.push(byId.get(kidId)!);
    }
    return node.level;
  };

  // Roots are entities whose parent is null or not present in WorldIR.
  const rootIds = entities.filter((e) => !e.parent_id || !byId.has(e.parent_id)).map((e) => e.id);
  for (const rid of rootIds) assign(rid, 0);

  // Sort each level and children alphabetically by label.
  for (const level of Object.keys(levels) as HierarchyLevel[]) {
    levels[level].sort((a, b) => a.label.localeCompare(b.label));
  }
  for (const node of byId.values()) {
    node.children.sort((a, b) => a.label.localeCompare(b.label));
  }

  const roots = rootIds.map((id) => byId.get(id)!).sort((a, b) => a.label.localeCompare(b.label));

  return { roots, byId, levels, totalEntities: entities.length };
}

export function filterHierarchyNodes(
  data: HierarchyData,
  query: string,
): HierarchyNode[] {
  const q = query.toLowerCase().trim();
  if (!q) return data.roots;
  const matches: HierarchyNode[] = [];
  for (const node of data.byId.values()) {
    if (node.label.toLowerCase().includes(q) || node.type.toLowerCase().includes(q)) {
      matches.push(node);
    }
  }
  return matches.sort((a, b) => a.label.localeCompare(b.label));
}

export function getAncestors(data: HierarchyData, id: string): HierarchyNode[] {
  const ancestors: HierarchyNode[] = [];
  let cur = data.byId.get(id)?.parentId;
  while (cur !== null && cur !== undefined) {
    const p = data.byId.get(cur);
    if (!p) break;
    ancestors.unshift(p);
    cur = p.parentId;
  }
  return ancestors;
}
