/** The place API (apps/api/routes_places.py): the areas holding a world. */
import { apiGet } from "./client";

export interface PlaceSourceDto {
  id: string;
  name: string;
  url: string;
  licence: string;
  attribution: string;
  year: number | null;
  retrieved_at: string;
}

export interface PlaceDto {
  id: string;
  name: string;
  level_name: string | null;
  source: PlaceSourceDto | null;
}

export interface PlaceMatchDto {
  level: number;
  level_name: string | null;
  status: "inside" | "uncertain" | "none";
  place: PlaceDto | null;
  candidates: PlaceDto[];
  reason: string;
}

export interface WorldPlaceDto {
  world_id: string;
  position: { lat: number; lon: number; accuracy_m: number | null } | null;
  /** smallest areas first */
  administrative: PlaceMatchDto[];
  reason: string | null;
}

export function getWorldPlace(worldId: string): Promise<WorldPlaceDto> {
  return apiGet<WorldPlaceDto>(`/api/worlds/${encodeURIComponent(worldId)}/place`);
}
