/**
 * Map style configuration (spec 36 §6 / PL06).
 *
 * Default style is OpenFreeMap Liberty — real tiles, commercial use allowed,
 * attribution required (MapLibre adds the attribution control). The style URL
 * can be overridden with NEXT_PUBLIC_MAP_STYLE_URL.
 *
 * Satellite is off by default: it appears only when both
 * NEXT_PUBLIC_SATELLITE_TILES_URL and NEXT_PUBLIC_SATELLITE_ATTRIBUTION are
 * set, because satellite imagery nearly always needs a paid licence or a key
 * that the owner must pick. http:// addresses are refused.
 */

export interface MapStyleConfig {
  styleUrl: string;
  /** Whether a satellite layer is enabled (both satellite env vars required). */
  satellite: boolean;
  satelliteUrl: string | null;
  satelliteAttribution: string | null;
}

const DEFAULT_STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";

function requireHttps(label: string, value: string | null | undefined): string | null {
  if (value == null) return null;
  if (String(value).startsWith("http://")) {
    throw new Error(`${label} must use https://, not http://`);
  }
  return String(value);
}

/** Read at call time so the value can be overridden in tests and in the
 *  browser (Next.js inlines NEXT_PUBLIC_* at build). */
export function mapStyleConfig(): MapStyleConfig {
  const rawStyle = process.env.NEXT_PUBLIC_MAP_STYLE_URL;
  const styleUrl = requireHttps("NEXT_PUBLIC_MAP_STYLE_URL", rawStyle) ?? DEFAULT_STYLE_URL;

  const rawSatUrl = process.env.NEXT_PUBLIC_SATELLITE_TILES_URL;
  const rawSatAttr = process.env.NEXT_PUBLIC_SATELLITE_ATTRIBUTION;
  const satUrl = requireHttps("NEXT_PUBLIC_SATELLITE_TILES_URL", rawSatUrl);
  const satAttr = requireHttps("NEXT_PUBLIC_SATELLITE_ATTRIBUTION", rawSatAttr);

  let satellite = false;
  let satelliteUrl: string | null = null;
  let satelliteAttribution: string | null = null;

  if (satUrl || satAttr) {
    if (!satUrl || !satAttr) {
      console.warn(
        "Satellite map requires both NEXT_PUBLIC_SATELLITE_TILES_URL and NEXT_PUBLIC_SATELLITE_ATTRIBUTION; " +
          "satellite disabled.",
      );
    } else {
      satellite = true;
      satelliteUrl = satUrl;
      satelliteAttribution = satAttr;
    }
  }

  return { styleUrl, satellite, satelliteUrl, satelliteAttribution };
}
