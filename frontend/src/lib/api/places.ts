/**
 * Place API client (docs/BUILD_SPEC.md section 16, PL04/PL05).
 *
 * Administrative places (borders) are shared map data; worlds are tenant-scoped, so every
 * answer here passes the same visibility rule as the world routes. Every answer that shows
 * boundary data names its source, licence, year (null when unknown) and attribution.
 */
import { apiGet } from "./client";

export interface PlaceSource {
  id: string;
  name: string;
  url: string | null;
  licence: string | null;
  attribution: string | null;
  year: number | null;
  retrieved_at: string | null;
}

export interface PlaceRow {
  id: string;
  name: string;
  system: string;
  level: string | null;
  level_name: string | null;
  country: string | null;
  valid_from: string | null;
  valid_to: string | null;
  source: PlaceSource | null;
}

export interface PlaceMatch {
  match_id: string | null;
  status: string | null;
  reason: string | null;
  level: string | null;
  level_name: string | null;
  place: PlaceRow | null;
  candidates: PlaceRow[];
}

export interface WorldPlacePosition {
  lat: number;
  lon: number;
  accuracy_m: number | null;
  from: "world" | "site_anchor";
  site_id: string | null;
}

export interface GetWorldPlaceResponse {
  world_id: string;
  position: WorldPlacePosition | null;
  physical: Array<{ kind: "world"; id: string; name: string }>;
  administrative: PlaceMatch[];
  sources: PlaceSource[];
  reason: string | null;
}

/** Where is one world, administratively: its position and the place path that contains it. */
export async function getWorldPlace(worldId: string): Promise<GetWorldPlaceResponse> {
  return apiGet<GetWorldPlaceResponse>(`/api/worlds/${encodeURIComponent(worldId)}/place`);
}

/** Resolve a lat/lon to the administrative places that contain it (used by the map). */
export async function resolvePosition(lat: number, lon: number, accuracy_m?: number): Promise<{
  matches: PlaceMatch[];
  sources: PlaceSource[];
  reason: string | null;
}> {
  const params = new URLSearchParams({ lat: String(lat), lon: String(lon) });
  if (accuracy_m != null) params.set("accuracy_m", String(accuracy_m));
  return apiGet<{ matches: PlaceMatch[]; sources: PlaceSource[]; reason: string | null }>(
    `/api/places/resolve?${params.toString()}`
  );
}

export interface PlaceParent extends PlaceRow {
  kind: string;
  overlap_fraction: number;
}

/** One place with its parents (the place path upwards). */
export async function getPlace(placeId: string): Promise<{ place: PlaceRow; parents: PlaceParent[] }> {
  return apiGet<{ place: PlaceRow; parents: PlaceParent[] }>(
    `/api/places/${encodeURIComponent(placeId)}`
  );
}
