/**
 * One view, shared by the 3D, plan and map panes (pure; no three.js, no map library). World plan coordinates are x/z
 * metres (y up). With the anchor's `rotation_deg` at 0, +x is east and -z is north; the rotation turns the world
 * clockwise seen from above, the same sense as placement rotations.
 */

import type { Anchor } from "../sites/compose-model";

export type FocusLink = ReturnType<typeof createFocusLink>;

export interface ViewFocus {
  x: number;
  z: number;
  /** width of ground the pane shows, metres */
  widthM: number;
  /** direction of screen-up, degrees clockwise from world -z */
  bearingDeg: number;
}

export interface MapFocus {
  lat: number;
  lon: number;
  widthM: number;
  /** degrees clockwise from true north */
  bearingDeg: number;
}

// ponytail: flat tangent plane at the anchor, good to centimetres over a site; a projection library for whole regions
const METRES_PER_DEG = (6_371_008.8 * Math.PI) / 180;
const turn = (deg: number) => ((deg % 360) + 360) % 360;
const wrapLon = (deg: number) => turn(deg + 180) - 180;

export function focusToMap(f: ViewFocus, anchor: Anchor): MapFocus {
  const r = (anchor.rotation_deg * Math.PI) / 180;
  const east = f.x * Math.cos(r) - f.z * Math.sin(r);
  const south = f.x * Math.sin(r) + f.z * Math.cos(r);
  return {
    lat: anchor.lat - south / METRES_PER_DEG,
    lon: wrapLon(anchor.lon + east / (METRES_PER_DEG * Math.cos((anchor.lat * Math.PI) / 180))),
    widthM: f.widthM,
    bearingDeg: turn(f.bearingDeg + anchor.rotation_deg),
  };
}

export function mapToFocus(m: MapFocus, anchor: Anchor): ViewFocus {
  const r = (anchor.rotation_deg * Math.PI) / 180;
  const east = wrapLon(m.lon - anchor.lon) * METRES_PER_DEG * Math.cos((anchor.lat * Math.PI) / 180);
  const south = (anchor.lat - m.lat) * METRES_PER_DEG;
  return {
    x: east * Math.cos(r) + south * Math.sin(r),
    z: south * Math.cos(r) - east * Math.sin(r),
    widthM: m.widthM,
    bearingDeg: turn(m.bearingDeg - anchor.rotation_deg),
  };
}

export const sameView = (a: ViewFocus, b: ViewFocus) =>
  Math.hypot(a.x - b.x, a.z - b.z) <= 0.01 && Math.abs(a.widthM - b.widthM) <= 0.01 &&
  Math.abs(turn(a.bearingDeg - b.bearingDeg + 180) - 180) <= 0.01;

/**
 * Passes one pane's view to the others, never back to itself. A pane moved this way reports the move too; that report
 * is dropped whether it comes at once or later (same view).
 */
export function createFocusLink() {
  const panes = new Map<string, (f: ViewFocus) => void>();
  let last: ViewFocus | null = null;
  let delivering = false;
  return {
    /** the view last shared, for a pane that has just been mounted */
    get focus() { return last; },
    join(pane: string, onFocus: (f: ViewFocus) => void): () => void {
      panes.set(pane, onFocus);
      return () => void panes.delete(pane);
    },
    send(from: string, focus: ViewFocus): void {
      if (delivering || (last && sameView(focus, last))) return;
      last = focus;
      delivering = true;
      try {
        for (const [pane, onFocus] of panes) if (pane !== from) onFocus(focus);
      } finally {
        delivering = false;
      }
    },
  };
}
