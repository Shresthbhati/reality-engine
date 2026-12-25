// VW04: No more ghost boxes.
// Decides how each entity that isn't part of the measured room shell is drawn:
// "mesh"   → the real mesh exists, draw it
// "bounds" → size known (bounds), shape not known: neutral block, no outline
// "hidden" → covered by the shell or an unmeasured room: nothing at all

import type { ShellRenderMode } from "./room-shell-model";

export interface EntityLike {
  type: string;
  hasMesh: boolean;
  coveredByShell: boolean;
}

export function entityDisplay(
  e: EntityLike,
  mode: ShellRenderMode,
  selected: boolean,
): "mesh" | "bounds" | "hidden" {
  // A real mesh wins over bounds in every mode.
  if (e.hasMesh) return "mesh";

  // Entities covered by the shell are hidden: the shell is the truth.
  if (e.coveredByShell && !selected) return "hidden";

  // Unmeasured rooms are hidden unless selected.
  if (e.type.toLowerCase() === "room" && !selected) return "hidden";

  // Everything else with known bounds: drawn as a neutral block.
  return "bounds";
}
