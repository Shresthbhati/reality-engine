/**
 * GE03 address search. There is no built-in service: the owner sets NEXT_PUBLIC_GEOCODER_URL to an https search
 * address that takes `q` and answers GeoJSON points (Nominatim with format=geojson, Photon and Pelias do).
 */
import { httpsOnly } from "./map-style.ts";

export interface FoundPlace {
  label: string;
  lat: number;
  lon: number;
}

export function geocoderAddress(setting: string | undefined): string | null {
  const address = setting?.trim();
  return address ? httpsOnly(address) : null;
}

export function searchUrl(address: string, text: string): string {
  const url = new URL(address);
  url.searchParams.set("q", text);
  return url.toString();
}

interface Feature {
  geometry?: { type?: string; coordinates?: unknown[] };
  properties?: { display_name?: unknown; label?: unknown; name?: unknown };
}

/** The reply comes from a server we do not run: only named points on the globe are offered. */
export function parsePlaces(reply: unknown): FoundPlace[] {
  const features = (reply as { features?: unknown } | null)?.features;
  if (!Array.isArray(features)) throw new Error("The address service did not answer with GeoJSON.");
  return (features as Feature[]).flatMap((f) => {
    const [lon, lat] = f?.geometry?.type === "Point" ? (f.geometry.coordinates ?? []) : [];
    const p = f?.properties ?? {};
    const label = [p.display_name, p.label, p.name].find((v): v is string => typeof v === "string" && v.trim() !== "");
    const onGlobe = typeof lat === "number" && typeof lon === "number" && Math.abs(lat) <= 90 && Math.abs(lon) <= 180;
    return label && onGlobe ? [{ label, lat, lon }] : [];
  });
}
