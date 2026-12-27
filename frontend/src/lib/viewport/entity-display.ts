/** Pure choice of how an entity is drawn (no three.js). Hidden entities stay in the tree and the Inspector. */

import type { ViewMode } from "./view-model";

// a room is a volume of space, not an object: a block there would be invented geometry
const SPACE_TYPES = new Set(["room", "corridor", "space"]);

export function entityDisplay(
  e: { type: string; hasMesh: boolean; coveredByShell: boolean }, mode: ViewMode, selected: boolean,
): "mesh" | "bounds" | "hidden" {
  if (e.hasMesh) return "mesh";
  if (e.coveredByShell || (SPACE_TYPES.has(e.type) && !selected)) return "hidden";
  return "bounds"; // the mode only changes how a block is painted, not whether there is one
}

/**
 * How a bounds block is painted. Real shows measured data: when the point cloud is on screen, a box of unknown shape
 * is left out so it cannot hide the points (selecting it draws its outline). Wireframe is edges only.
 */
export function blockPaint(
  mode: ViewMode, e: { cloudShown: boolean; photoShape: boolean; selected: boolean },
): "solid" | "tint" | "edges" | "none" {
  if (mode === "clay") return "solid";
  if (mode === "wireframe") return "edges";
  if (mode !== "realistic") return "tint";
  if (e.photoShape || !e.cloudShown) return "solid";
  return e.selected ? "edges" : "none";
}
