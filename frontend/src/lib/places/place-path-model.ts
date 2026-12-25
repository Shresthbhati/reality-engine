/**
 * Place path model (spec 36 §16 / PL05 — "Where am I").
 *
 * Turns `GET /api/worlds/:id/place` into two breadcrumb rows:
 *
 *   *Physical:*  Room › Storey › Building   (the world itself, today)
 *   *Administrative:* City › District › State › Country  (from border data)
 *
 * A level that could not be pinned down is shown as `District: A or B?` with the
 * reason on hover; missing levels are left out, never guessed. A world without a
 * position shows `Place on map`. Pure transformation — no fetching — so it stays
 * unit-testable (tests/contract/place-path-model.test.mts).
 */
import type { GetWorldPlaceResponse, PlaceRow, PlaceSource } from "@/lib/api/places";

export interface PathNode {
  id: string;
  /** Display name for the breadcrumb. */
  label: string;
  level: string | null;
  levelName: string | null;
  /** One unambiguous place. False when several candidates compete. */
  certain: boolean;
  /** Candidate names when uncertain. */
  alternatives: string[] | null;
  /** Why uncertain or missing — shown on hover. */
  reason: string | null;
  /** Border source, for the level card (source / licence / year). */
  source: PlaceSource | null;
}

export interface PlacePath {
  physicalRow: PathNode[];
  administrativeRow: PathNode[];
  hasPosition: boolean;
  /** Shown when the world has no position at all. */
  noPositionMessage: string | null;
}

function nodeFromPlace(place: PlaceRow | null): PathNode {
  if (!place) {
    return {
      id: "",
      label: "",
      level: null,
      levelName: null,
      certain: false,
      alternatives: null,
      reason: null,
      source: null,
    };
  }
  return {
    id: place.id,
    label: place.name,
    level: place.level,
    levelName: place.level_name,
    certain: true,
    alternatives: null,
    reason: null,
    source: place.source ?? null,
  };
}

/** One administrative match → one path node. Uncertain when several candidates
 *  compete and no single place won. Returns null when the level is missing
 *  (no place and no candidates) — it is left out, never guessed. */
function nodeFromMatch(match: { place: PlaceRow | null; candidates: PlaceRow[]; level_name: string | null; reason: string | null }): PathNode | null {
  const { place, candidates, level_name, reason } = match;
  const alternatives = candidates.map((c) => c.name).filter(Boolean);

  if (place) {
    return nodeFromPlace(place);
  }

  // Missing entirely: no place and no candidates → leave out, never guess.
  if (alternatives.length === 0) return null;

  // Uncertain: several candidates, none won.
  const primary = candidates[0];
  const label = level_name && alternatives.length > 1
    ? `${level_name}: ${alternatives.join(" or ")}?`
    : (primary?.name ?? "Unknown place");
  return {
    id: primary?.id ?? "",
    label,
    level: primary?.level ?? null,
    levelName: primary?.level_name ?? level_name ?? null,
    certain: false,
    alternatives: alternatives.length > 1 ? alternatives : null,
    reason: reason ?? null,
    source: primary?.source ?? null,
  };
}

/** Build the two breadcrumb rows. */
export function placePathModel(response: GetWorldPlaceResponse): PlacePath {
  const { position, physical, administrative, reason } = response;
  const hasPosition = position != null;

  const physicalRow = (physical ?? []).map((p) => ({
    id: p.id,
    label: p.name,
    level: null,
    levelName: null,
    certain: true,
    alternatives: null,
    reason: null,
    source: null,
  }));

  // Administrative: largest-first from the resolver; display smallest-first.
  const administrativeRow = [...(administrative ?? [])]
    .reverse()
    .map((m) => nodeFromMatch(m))
    .filter((n): n is PathNode => n != null);

  return {
    physicalRow,
    administrativeRow,
    hasPosition,
    noPositionMessage: hasPosition ? null : "Place on map",
  };
}
