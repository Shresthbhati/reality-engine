/** The pure decisions behind the split view: which panes exist, the fade, what goes on the map, camera <-> focus. */

import type { Anchor } from "../sites/compose-model";
import { focusToMap, type ViewFocus } from "./linked-camera.ts";
import { PERSPECTIVE_FOV } from "./view-model.ts";

export type SplitLayout = "3d" | "plan" | "split" | "map" | "map3d";

/** Below this width of ground the map gives way to 3D; the crossfade ends at half of it. */
export const FADE_START_M = 200;
export const mapFade = (widthM: number) => Math.min(1, Math.max(0, (FADE_START_M - widthM) / (FADE_START_M / 2)));

/** Which panes are mounted. A pane that is false does not exist: no scene, no map, no loop. */
export function panesFor(layout: SplitLayout, hasPosition: boolean, fade: number) {
  const alone = layout === "map" && hasPosition;
  return {
    map: (layout === "map3d" && hasPosition) || (alone && fade < 1),
    three: layout === "3d" || layout === "split" || layout === "map3d" || (alone && fade > 0),
    plan: layout === "plan" || layout === "split",
    placeOnMap: !hasPosition && (layout === "map" || layout === "map3d"),
  };
}

/** Plan polygons (world x/z) as GeoJSON on the map, at true size and rotation; the selected one is marked. */
export function planFeatures(
  items: Array<{ id: string; kind: string; polygon: [number, number][] }>, anchor: Anchor, selectedId: string | null,
) {
  return {
    type: "FeatureCollection" as const,
    features: items.map((item) => {
      const ring = item.polygon.map(([x, z]) => {
        const at = focusToMap({ x, z, widthM: 0, bearingDeg: 0 }, anchor);
        return [at.lon, at.lat];
      });
      return {
        type: "Feature" as const,
        properties: { id: item.id, kind: item.kind, selected: item.id === selectedId },
        geometry: { type: "Polygon" as const, coordinates: [[...ring, ring[0]]] },
      };
    }),
  };
}

interface PlacedSite {
  anchor?: Anchor | null;
  placements: Array<{ world_id: string; center_m: { x: number; z: number }; rotation_deg: number }>;
}

/**
 * Where this world's own origin is on Earth, or null when nothing says. A site places a world by its footprint centre
 * (`centre`, world x/z), as world_ir/compose.py does. ponytail: placement `scale` is taken as 1.
 */
export function worldAnchor(
  site: PlacedSite | null, worldId: string, centre: { x: number; z: number },
  own: { lat?: number | null; lng?: number | null } | null,
): Anchor | null {
  const placement = site?.placements.find((p) => p.world_id === worldId);
  if (site?.anchor && placement) {
    const turned = (placement.rotation_deg * Math.PI) / 180;
    const x = placement.center_m.x - (centre.x * Math.cos(turned) - centre.z * Math.sin(turned));
    const z = placement.center_m.z - (centre.x * Math.sin(turned) + centre.z * Math.cos(turned));
    const origin = focusToMap({ x, z, widthM: 0, bearingDeg: 0 }, site.anchor);
    return { lat: origin.lat, lon: origin.lon, rotation_deg: (site.anchor.rotation_deg + placement.rotation_deg) % 360 };
  }
  return own?.lat != null && own.lng != null ? { lat: own.lat, lon: own.lng, rotation_deg: 0 } : null;
}

interface Pose { position: [number, number, number]; target: [number, number, number] }

const HALF_FOV_TAN = Math.tan((PERSPECTIVE_FOV * Math.PI) / 360);

export function focusFromPose({ position, target }: Pose, aspect: number): ViewFocus {
  const [dx, dy, dz] = [0, 1, 2].map((i) => target[i] - position[i]);
  return {
    x: target[0],
    z: target[2],
    widthM: 2 * Math.hypot(dx, dy, dz) * HALF_FOV_TAN * aspect,
    bearingDeg: ((Math.atan2(dx, -dz) * 180) / Math.PI + 360) % 360,
  };
}

/** The pose showing `f`, at the current pose's tilt and target height. */
export function poseFromFocus(f: ViewFocus, { position, target }: Pose, aspect: number): Pose {
  const [ox, oy, oz] = [0, 1, 2].map((i) => position[i] - target[i]);
  const tilt = Math.atan2(oy, Math.hypot(ox, oz));
  const distance = f.widthM / (2 * HALF_FOV_TAN * aspect);
  const flat = distance * Math.cos(tilt);
  const bearing = (f.bearingDeg * Math.PI) / 180;
  const to: [number, number, number] = [f.x, target[1], f.z];
  return { position: [f.x - Math.sin(bearing) * flat, target[1] + distance * Math.sin(tilt), f.z + Math.cos(bearing) * flat], target: to };
}

// MapLibre: the world is 512 px wide at zoom 0
const groundAtZoom0 = (lat: number, px: number) => (40_075_016.686 * Math.cos((lat * Math.PI) / 180) * px) / 512;
export const zoomForWidth = (widthM: number, lat: number, px: number) => Math.log2(groundAtZoom0(lat, px) / widthM);
export const widthForZoom = (zoom: number, lat: number, px: number) => groundAtZoom0(lat, px) / 2 ** zoom;
