"use client";

/** 3D · Plan · Map · Plan + 3D · Map + 3D. One 3D scene and one map at most; a pane a layout drops is unmounted. */

import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useRouter } from "next/navigation";
import type { GeoJSONSource, Map as MapLibreMap, MapLayerMouseEvent } from "maplibre-gl";
import WorldMap from "@/components/map/WorldMap";
import { findWorldSite, sitePage } from "@/components/studio/PlacePath";
import { useApi } from "@/lib/api/hooks";
import { buildFloorPlan } from "@/lib/studio/floor-plan-model";
import { focusToMap, mapToFocus, type FocusLink, type ViewFocus } from "@/lib/viewport/linked-camera";
import { mapFade, panesFor, planFeatures, widthForZoom, worldAnchor, zoomForWidth, type SplitLayout } from "@/lib/viewport/split-model";
import type { Anchor } from "@/lib/sites/compose-model";
import type { WorldIR } from "@/types/worldir";

/** Ground width the map alone opens at: wide enough that it is a map, not yet the fade. */
const MAP_START_M = 500;

const PANE = "relative h-full min-h-0 overflow-hidden";

export default function SplitView({ layout, link, worldId, world, ownPosition, selectedEntityId, onSelectEntity, three, plan }: {
  layout: SplitLayout;
  link: FocusLink;
  worldId: string;
  world: WorldIR | null;
  ownPosition: { lat?: number | null; lng?: number | null } | null;
  selectedEntityId: string | null;
  onSelectEntity: (id: string) => void;
  three: ReactNode;
  plan: ReactNode;
}) {
  const wantsMap = layout === "map" || layout === "map3d";
  const { data: site, isLoading } = useApi(async () => (wantsMap && worldId ? findWorldSite(worldId) : null), [worldId, wantsMap]);
  const floor = useMemo(() => buildFloorPlan(world), [world]);
  const centreX = floor.bounds ? (floor.bounds.minX + floor.bounds.maxX) / 2 : 0;
  const centreZ = floor.bounds ? (floor.bounds.minZ + floor.bounds.maxZ) / 2 : 0;
  const lat = ownPosition?.lat, lng = ownPosition?.lng;
  const anchor = useMemo(
    () => worldAnchor(site ?? null, worldId, { x: centreX, z: centreZ }, { lat, lng }),
    [site, worldId, centreX, centreZ, lat, lng],
  );

  const [widthM, setWidthM] = useState(() => link.focus?.widthM ?? MAP_START_M);
  useEffect(() => link.join("split", (f) => setWidthM(f.widthM)), [link]);
  const hasPosition = anchor !== null;
  useEffect(() => {
    if (layout !== "map" || !hasPosition) return;
    const at = link.focus ?? { x: centreX, z: centreZ, widthM: 0, bearingDeg: 0 };
    link.send("open-map", { ...at, widthM: Math.max(at.widthM, MAP_START_M) });
    // only on arriving at the map: a later refetch of the world must not zoom back out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layout, hasPosition, link]);

  const fade = mapFade(widthM);
  const panes = panesFor(layout, hasPosition, fade);
  const alone = layout === "map"; // the map and 3D lie on top of each other and crossfade
  const two = (panes.three && (panes.plan || (!alone && (panes.map || panes.placeOnMap))));
  const router = useRouter();

  return (
    <div
      className={two ? "grid h-full w-full grid-cols-1 divide-y divide-[var(--border)] lg:grid-cols-2 lg:divide-x lg:divide-y-0" : "relative h-full w-full"}
      data-testid={layout === "split" ? "split-3d-2d-view" : "split-view"}
    >
      {panes.map && anchor && (
        <div key="map" data-testid="pane-map" className={alone ? "absolute inset-0" : PANE}>
          <MapPane link={link} anchor={anchor} items={floor.items} centre={{ x: centreX, z: centreZ }} selectedEntityId={selectedEntityId} onSelectEntity={onSelectEntity} />
        </div>
      )}
      {panes.placeOnMap && (
        <div key="place" className={`${PANE} flex flex-col items-center justify-center gap-2 text-xs text-[var(--text-secondary)]`}>
          {isLoading ? (
            <p role="status">Finding the position…</p>
          ) : (
            <>
              <p>This world is not georeferenced (no position on Earth), so there is no map.</p>
              <button type="button" className="text-[var(--accent)] underline cursor-pointer" onClick={async () => router.push(await sitePage(worldId))}>
                Place on map
              </button>
            </>
          )}
        </div>
      )}
      {panes.three && (
        <div
          key="three"
          data-testid="pane-3d"
          className={alone ? "absolute inset-0 bg-[var(--bg-base)]" : PANE}
          style={alone ? { opacity: fade, pointerEvents: fade >= 0.5 ? "auto" : "none" } : undefined}
        >
          {three}
        </div>
      )}
      {panes.plan && <div key="plan" data-testid="pane-plan" className={PANE}>{plan}</div>}
    </div>
  );
}

function MapPane({ link, anchor, items, centre, selectedEntityId, onSelectEntity }: {
  link: FocusLink;
  anchor: Anchor;
  items: Parameters<typeof planFeatures>[0];
  centre: { x: number; z: number };
  selectedEntityId: string | null;
  onSelectEntity: (id: string) => void;
}) {
  const [map, setMap] = useState<MapLibreMap | null>(null);
  const data = useMemo(() => planFeatures(items, anchor, selectedEntityId), [items, anchor, selectedEntityId]);
  const [start] = useState(() => focusToMap(link.focus ?? { ...centre, widthM: MAP_START_M, bearingDeg: 0 }, anchor));

  useEffect(() => {
    if (!map) return;
    const px = () => map.getContainer().clientWidth || 800;
    const apply = (f: ViewFocus) => {
      const to = focusToMap(f, anchor);
      map.jumpTo({ center: [to.lon, to.lat], zoom: zoomForWidth(to.widthM, to.lat, px()), bearing: to.bearingDeg });
    };
    // only the person's own moves are passed on; `jumpTo` above has no originalEvent
    const moved = (e: { originalEvent?: unknown }) => {
      if (!e.originalEvent) return;
      const { lat, lng } = map.getCenter();
      link.send("map", mapToFocus({ lat, lon: lng, widthM: widthForZoom(map.getZoom(), lat, px()), bearingDeg: map.getBearing() }, anchor));
    };
    apply(link.focus ?? { ...mapToFocus(start, anchor) });
    map.on("move", moved);
    const leave = link.join("map", apply);
    return () => {
      leave();
      map.off("move", moved);
    };
  }, [map, link, anchor, start]);

  useEffect(() => {
    if (!map) return;
    const primary = getComputedStyle(document.documentElement).getPropertyValue("--primary").trim() || "gray";
    const draw = () => {
      const source = map.getSource("plan") as GeoJSONSource | undefined;
      if (source) return void source.setData(data);
      map.addSource("plan", { type: "geojson", data });
      map.addLayer({ id: "plan-fill", type: "fill", source: "plan", paint: { "fill-color": primary, "fill-opacity": ["case", ["get", "selected"], 0.6, 0.12] } });
      map.addLayer({ id: "plan-line", type: "line", source: "plan", paint: { "line-color": primary, "line-width": ["case", ["get", "selected"], 3, 1] } });
    };
    draw();
    map.on("style.load", draw); // the plain background that replaces a failed map server drops added layers
    return () => void map.off("style.load", draw);
  }, [map, data]);

  useEffect(() => {
    if (!map) return;
    const pick = (e: MapLayerMouseEvent) => {
      // the smallest thing under the pointer is drawn last: furniture and walls win over the room around them
      const id = e.features?.[0]?.properties?.id;
      if (typeof id === "string") onSelectEntity(id);
    };
    map.on("click", "plan-fill", pick);
    return () => void map.off("click", "plan-fill", pick);
  }, [map, onSelectEntity]);

  return <WorldMap center={[start.lon, start.lat]} zoom={zoomForWidth(start.widthM, start.lat, 800)} bearing={start.bearingDeg} onLoad={setMap} />;
}
