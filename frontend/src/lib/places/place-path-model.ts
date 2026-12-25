/** "Where am I" (PL05): what may be claimed about a place. Uncertain stays uncertain, missing levels are left out. */
import type { PlaceDto, PlaceMatchDto } from "../api/places.ts";

export interface PlaceCard {
  name: string;
  source: string;
  attribution: string | null;
}

export interface PlaceLevel {
  key: string;
  text: string;
  /** set when uncertain */
  reason?: string;
  kind: string;
  cards: PlaceCard[];
}

interface Node {
  id: string;
  type: string;
  name?: string;
  parent_id?: string;
  relationships?: { type?: string; kind?: string; target_id: string }[]; // the backend writes `kind`
}

const card = ({ name, source }: PlaceDto): PlaceCard => ({
  name,
  source: source ? `${source.name}, ${source.year ?? "year unknown"}, ${source.licence}` : "Source not recorded",
  attribution: source?.attribution ?? null,
});

export function adminPath(matches: PlaceMatchDto[]): PlaceLevel[] {
  return matches.flatMap((m) => {
    const found = m.place ? [m.place] : m.candidates;
    if (m.status === "none" || found.length === 0) return [];
    const kind = m.level_name ?? `Level ${m.level}`;
    const names = found.map((p) => p.name).join(" or ");
    const uncertain = m.status === "uncertain";
    return [{ key: `admin-${m.level}`, kind, text: uncertain ? `${kind}: ${names}?` : names, reason: uncertain ? m.reason : undefined, cards: found.map(card) }];
  });
}

const RUNGS: [string, string[]][] = [
  ["Room", ["room", "corridor", "space"]],
  ["Storey", ["storey", "level"]],
  ["Building", ["building"]],
];

/** Room, storey and building around the selection, from parent_id and "contains" only. Empty without a room. */
export function physicalPath(entities: Record<string, Node>, selectedId: string | null): PlaceLevel[] {
  const holder = new Map<string, string>();
  for (const e of Object.values(entities)) {
    for (const r of e.relationships ?? []) if ((r.kind ?? r.type) === "contains") holder.set(r.target_id, e.id);
  }
  const chain: Node[] = [];
  const seen = new Set<string>();
  for (let id = selectedId; id && entities[id] && !seen.has(id); id = entities[id]!.parent_id ?? holder.get(id) ?? null) {
    seen.add(id);
    chain.push(entities[id]!);
  }
  const levels = RUNGS.flatMap(([kind, types]) => {
    const e = chain.find((n) => types.includes(n.type));
    if (!e) return [];
    const name = e.name || e.id;
    return [{ key: kind.toLowerCase(), kind, text: name, cards: [{ name, source: "From this world's model", attribution: null }] }];
  });
  return levels[0]?.kind === "Room" ? levels : [];
}
