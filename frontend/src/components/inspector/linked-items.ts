import type { Entity } from "@/types/worldir";
import { roomMembers } from "@/lib/inspector/confidence-model";
import {
  entityKind,
  hostedOpeningIds,
  isEvidencePlane,
  openingHostId,
  type EntityKind,
} from "@/lib/inspector/entity-facts";

/** The "Walls", "Part of", … groups of the Properties tab. */
export function linkedItems(
  entity: Entity,
  entities: Record<string, Entity>,
  kind: EntityKind,
  parentEntity: Entity | null,
  childrenList: Entity[],
) {
  const roomOf = (e: Entity): string | null => {
    const direct = e.custom_properties?.room_id;
    if (typeof direct === "string" && entities[direct]) return direct;
    const rel = (e.relationships ?? []).find((r) => entities[r.target_id]?.type === "room" && (r.kind === "part_of" || r.type === "part_of"));
    return rel ? rel.target_id : null;
  };
  const idList = (key: string): string[] => {
    const v = entity.custom_properties?.[key];
    return Array.isArray(v) ? (v as unknown[]).filter((x): x is string => typeof x === "string" && !!entities[x]) : [];
  };

  const linked: Array<{ title: string; ids: string[] }> = [];
  if (kind === "room") {
    const members = roomMembers(entity, entities as never).filter((m) => !isEvidencePlane(m as never)) as Entity[];
    const by = (k: EntityKind) => members.filter((m) => entityKind(m) === k).map((m) => m.id);
    linked.push(
      { title: "Walls", ids: by("wall") }, { title: "Doors", ids: by("door") }, { title: "Windows", ids: by("window") },
      { title: "Furniture", ids: by("furniture") }, { title: "Floor", ids: by("floor") }, { title: "Ceiling", ids: by("ceiling") },
      { title: "Connected spaces", ids: [...idList("connected_corridor_ids"), ...idList("adjacent_room_ids")] },
    );
  } else if (kind === "wall") {
    linked.push({ title: "Openings in this wall", ids: hostedOpeningIds(entity as never, entities as never) });
    const rid = roomOf(entity);
    if (rid) linked.push({ title: "Part of", ids: [rid] });
  } else if (kind === "window" || kind === "door") {
    const host = openingHostId(entity as never, entities as never);
    if (host) linked.push({ title: "In wall", ids: [host] });
    const rid = roomOf(entity);
    if (rid) linked.push({ title: "Part of", ids: [rid] });
  } else if (kind === "furniture") {
    const rests = (entity.relationships ?? []).filter((r) => (r.kind ?? r.type) === "rests_on" && entities[r.target_id]).map((r) => r.target_id);
    linked.push({ title: "Resting on", ids: rests });
    const rid = roomOf(entity);
    if (rid) linked.push({ title: "Part of", ids: [rid] });
  } else if (kind === "floor" || kind === "ceiling") {
    const rid = roomOf(entity);
    if (rid) linked.push({ title: "Part of", ids: [rid] });
  } else {
    linked.push(
      { title: "Levels", ids: idList("storey_ids") }, { title: "Rooms", ids: idList("room_ids") },
      { title: "Connected rooms", ids: idList("connected_room_ids") }, { title: "Connected levels", ids: idList("connected_level_ids") },
      { title: "Doors", ids: idList("door_ids") }, { title: "Windows", ids: idList("window_ids") },
    );
  }
  if (kind === "other") {
    if (parentEntity) linked.push({ title: "Part of", ids: [parentEntity.id] });
    linked.push({ title: "Contains", ids: childrenList.map((c) => c.id) });
  }
  const shownLinked = linked.map((l) => ({ ...l, ids: [...new Set(l.ids)].filter((id) => entities[id] && !isEvidencePlane(entities[id] as never)) })).filter((l) => l.ids.length > 0);
  return shownLinked;
}
