/** Which map to draw, decided from public env values. Pure, so Node can test it. */
import type { GeoJSONPolygonFeature } from "../api/geo-anchor-model.ts";

/** OpenFreeMap: no key, commercial use allowed. Its attribution comes with the style and MapLibre shows it. */
export const DEFAULT_MAP_STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";

export interface MapEnv {
  styleUrl?: string;
  satelliteUrl?: string;
  satelliteAttribution?: string;
}

export interface MapConfig {
  /** null = the owner's address was refused, so no provider is used. */
  styleUrl: string | null;
  styleProblem: string | null;
  /** No built-in provider: satellite pictures need a licence or a key the owner picks. */
  satellite: { tiles: string; attribution: string } | null;
}

/** Full literal names: Next.js only inlines `process.env.NEXT_PUBLIC_*` written out like this. */
export function publicMapEnv(): MapEnv {
  return {
    styleUrl: process.env.NEXT_PUBLIC_MAP_STYLE_URL,
    satelliteUrl: process.env.NEXT_PUBLIC_SATELLITE_TILES_URL,
    satelliteAttribution: process.env.NEXT_PUBLIC_SATELLITE_ATTRIBUTION,
  };
}

/** The address unchanged if it is absolute https, otherwise null. */
export function httpsOnly(address: string): string | null {
  try {
    return new URL(address).protocol === "https:" ? address : null;
  } catch {
    return null;
  }
}

export function resolveMapConfig(env: MapEnv, warn: (message: string) => void): MapConfig {
  const override = env.styleUrl?.trim();
  // No fallback to the public provider: an owner who set their own server controls where the viewed area goes.
  const styleProblem = override && !httpsOnly(override) ? "NEXT_PUBLIC_MAP_STYLE_URL is not an https address." : null;
  if (styleProblem) warn(styleProblem);

  const tiles = env.satelliteUrl?.trim();
  const attribution = env.satelliteAttribution?.trim();
  let satellite: MapConfig["satellite"] = null;
  if (tiles && attribution) {
    if (httpsOnly(tiles)) satellite = { tiles, attribution };
    else warn("NEXT_PUBLIC_SATELLITE_TILES_URL is not an https address; satellite is off.");
  } else if (tiles || attribution) {
    warn("Satellite is off: set both NEXT_PUBLIC_SATELLITE_TILES_URL and NEXT_PUBLIC_SATELLITE_ATTRIBUTION.");
  }

  return { styleUrl: styleProblem ? null : override || DEFAULT_MAP_STYLE_URL, styleProblem, satellite };
}

/** An error before the style has loaded means there is no map to draw on; later errors are single tiles. */
export function mapFailureNeedsPlainBackground(styleLoaded: boolean): boolean {
  return !styleLoaded;
}

/**
 * Judge once the map is idle, when every request has settled. Counts rather than error events, because MapLibre
 * raises no error for a tile answered 404.
 */
export function tilesUnavailable({ requested, succeeded, aborted }: { requested: number; succeeded: number; aborted: number }): boolean {
  return succeeded === 0 && requested - aborted >= 1;
}

/** [[west, south], [east, north]] of a building outline, or null when it has no points. */
export function outlineBounds(outline: GeoJSONPolygonFeature): [[number, number], [number, number]] | null {
  const points = outline.geometry.coordinates.flat();
  if (points.length === 0) return null;
  const lngs = points.map((p) => p[0]);
  const lats = points.map((p) => p[1]);
  return [
    [Math.min(...lngs), Math.min(...lats)],
    [Math.max(...lngs), Math.max(...lats)],
  ];
}
