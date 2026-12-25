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
