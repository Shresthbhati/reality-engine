"use client";

import { useEffect, useRef, useState } from "react";
import { Map as MapLibreMap, NavigationControl } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import RetryButton from "@/components/mobile/RetryButton";
import AddressSearch from "@/components/map/AddressSearch";
import type { GeoJSONPolygonFeature } from "@/lib/api/geo-anchor-model";
import {
  mapFailureNeedsPlainBackground,
  outlineBounds,
  publicMapEnv,
  resolveMapConfig,
  tilesUnavailable,
  type MapConfig,
} from "@/lib/map/map-style";

// Resolved once, so a configuration warning is not repeated for every map.
let cachedConfig: MapConfig | undefined;
const mapConfig = () => (cachedConfig ??= resolveMapConfig(publicMapEnv(), (m) => console.warn(m)));

const token = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "gray";

export interface WorldMapProps {
  center?: [number, number];
  zoom?: number;
  /** Real MapLibre camera pitch in degrees. 0 = flat 2D top-down, >0 = tilted
   * 3D perspective — a genuine map capability, not a decorative toggle. */
  pitch?: number;
  bearing?: number;
  className?: string;
  /** Building outline in WGS84. It stays visible when the map server is down. */
  outline?: GeoJSONPolygonFeature;
  /** Hands back the live map instance so callers can add real layers
   * (Session/Evidence/Place markers, a spatial-selection rectangle) without
   * WorldMap needing to know about every possible layer type. */
  onLoad?: (map: MapLibreMap) => void;
  onClick?: (lngLat: { lng: number; lat: number }) => void;
}

export default function WorldMap({ center = [0, 20], zoom = 1.4, pitch = 0, bearing = 0, className, outline, onLoad, onClick }: WorldMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [failure, setFailure] = useState<string | null>(null);
  const [hasSatellite, setHasSatellite] = useState(false);
  const [satelliteOn, setSatelliteOn] = useState(false);
  // From build-time env only, so server and browser render the same.
  const { styleUrl, styleProblem } = mapConfig();
  const problem = styleProblem ?? failure;

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const config = mapConfig();
    const plainStyle = () => ({
      version: 8 as const,
      sources: {},
      layers: [{ id: "bg", type: "background" as const, paint: { "background-color": token("--bg-base") } }],
    });
    const map = new MapLibreMap({
      container: containerRef.current,
      style: config.styleUrl ?? plainStyle(),
      center,
      zoom,
      pitch,
      bearing,
      attributionControl: { compact: true },
    });
    map.addControl(new NavigationControl({ showCompass: false }), "top-right");

    let styleLoaded = false;
    let plain = config.styleUrl === null;
    const fallBack = (reason: string) => {
      plain = true;
      setFailure(reason);
      map.setStyle(plainStyle(), { diff: false });
    };
    map.on("error", (e) => {
      console.error(e.error);
      if (!plain && mapFailureNeedsPlainBackground(styleLoaded)) fallBack(e.error?.message ?? "The map server did not answer.");
    });

    // The style can arrive while every tile fails. The outline is local data, so its tiles do not count.
    const tiles = { requested: 0, succeeded: 0, aborted: 0 };
    const count = (key: keyof typeof tiles) => (e: object) => {
      const { tile, sourceId } = e as { tile?: unknown; sourceId?: string };
      if (tile && sourceId !== "outline") tiles[key] += 1;
    };
    map.on("dataloading", count("requested"));
    map.on("data", count("succeeded"));
    map.on("dataabort", count("aborted"));
    map.on("idle", () => {
      if (!plain && tilesUnavailable(tiles)) fallBack("No map tiles could be loaded.");
    });
    // Runs for the server's style, or for the plain background that replaces it.
    map.on("style.load", () => {
      styleLoaded = true;
      if (config.satellite) {
        map.addSource("satellite", { type: "raster", tiles: [config.satellite.tiles], tileSize: 256, attribution: config.satellite.attribution });
        map.addLayer({ id: "satellite", type: "raster", source: "satellite", layout: { visibility: "none" } });
        setHasSatellite(true);
        setSatelliteOn(false);
      }
      if (outline) {
        map.addSource("outline", { type: "geojson", data: outline });
        map.addLayer({ id: "outline-fill", type: "fill", source: "outline", paint: { "fill-color": token("--primary"), "fill-opacity": 0.2 } });
        map.addLayer({ id: "outline-line", type: "line", source: "outline", paint: { "line-color": token("--primary"), "line-width": 2 } });
      }
    });
    const bounds = outline && outlineBounds(outline);
    if (bounds) map.fitBounds(bounds, { padding: 32, duration: 0, maxZoom: 19 });

    map.on("load", () => onLoad?.(map));
    map.on("click", (e) => onClick?.({ lng: e.lngLat.lng, lat: e.lngLat.lat }));
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [attempt]);

  // React to pitch/bearing changes after initial mount (e.g. a 2D/3D toggle).
  useEffect(() => {
    mapRef.current?.easeTo({ pitch, bearing, duration: 400 });
  }, [pitch, bearing]);

  const toggleSatellite = () => {
    mapRef.current?.setLayoutProperty("satellite", "visibility", satelliteOn ? "none" : "visible");
    setSatelliteOn(!satelliteOn);
  };

  return (
    <div className={className} style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", position: "relative" }}>
      <div ref={containerRef} style={{ flex: 1, minHeight: 0 }} />
      <AddressSearch className="absolute bottom-6 left-2 z-10 w-72 max-w-[80%]" onPick={(p) => mapRef.current?.flyTo({ center: [p.lon, p.lat], zoom: 17 })} />
      <p className="shrink-0 px-2 text-[11px] leading-4" style={{ background: "var(--bg-base)", color: "var(--text-tertiary)" }}>
        {styleUrl !== null || satelliteOn
          ? "The map area you view is sent to the tile provider."
          : "No map provider is in use, so the viewed map area is not sent."}
      </p>
      {hasSatellite && (
        <button
          type="button"
          aria-pressed={satelliteOn}
          onClick={toggleSatellite}
          className="absolute top-20 right-2 z-10 h-8 px-2 rounded-md text-xs font-medium"
          style={{ background: "var(--bg-elevated)", color: "var(--text-primary)", border: "1px solid var(--border)" }}
        >
          Satellite
        </button>
      )}
      {/* Switch to StateBlock kind="error" once UI07 is merged. */}
      {problem && (
        <div
          role="alert"
          className="absolute top-2 left-2 z-20 max-w-[min(18rem,80%)] rounded-md px-3 py-2 text-xs"
          style={{ background: "var(--bg-elevated)", color: "var(--text-secondary)", border: "1px solid var(--border)" }}
        >
          <p style={{ color: "var(--text-primary)" }}>Couldn&apos;t load the map.</p>
          <p className="break-words">{problem}</p>
          {/* A refused address is fixed by configuration, not by retrying. */}
          {!styleProblem && (
            <RetryButton
              label="Retry"
              onRetry={() => {
                setFailure(null);
                setAttempt((n) => n + 1);
              }}
            />
          )}
        </div>
      )}
    </div>
  );
}
