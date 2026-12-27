/** Pure choice of how an entity is drawn (no three.js). Hidden entities stay in the tree and the Inspector. */

import type { ViewMode } from "./view-model";

// a room is a volume of space, not an object: a block there would be invented geometry
const SPACE_TYPES = new Set(["room", "corridor", "space"]);
// a building or storey with parts is the volume around them; one with only a size is still a block
const GROUP_TYPES = new Set(["building", "storey", "level"]);

export function isGroup(e: { type: string; contains?: boolean }): boolean {
  return GROUP_TYPES.has(e.type) && !!e.contains;
}

export function entityDisplay(
  e: { type: string; hasMesh: boolean; coveredByShell: boolean; contains?: boolean }, mode: ViewMode, selected: boolean,
): "mesh" | "bounds" | "hidden" {
  if (e.hasMesh) return "mesh";
  const volume = SPACE_TYPES.has(e.type) || isGroup(e);
  if (e.coveredByShell || (volume && !selected)) return "hidden";
  return "bounds"; // the mode only changes how a block is painted, not whether there is one
}

/**
 * How a bounds block is painted. Real shows measured data: when the point cloud is on screen, a box of unknown shape
 * is left out so it cannot hide the points (selecting it draws its outline). Wireframe is edges only.
 */
export function blockPaint(
  mode: ViewMode, e: { cloudShown: boolean; photoShape: boolean; selected: boolean; group?: boolean },
): "solid" | "tint" | "edges" | "none" {
  if (e.group) return "edges"; // selected building or storey: outline it, never wall up its rooms
  if (mode === "clay") return "solid";
  if (mode === "wireframe") return "edges";
  if (mode !== "realistic") return "tint";
  if (e.photoShape || !e.cloudShown) return "solid";
  return e.selected ? "edges" : "none";
}
