// VW02: Real surface materials for the Three.js viewport.
//
// Defaults are for drawing only: never written into the world or shown in the
// Inspector as facts. A hypothesis (user-stated roughness/metallic) wins over
// the display default.

import type { ShellKind } from "./room-shell-model";

const CLAMP = (v: number | undefined): number | undefined =>
  v === undefined || !Number.isFinite(v) || v < 0 || v > 1 ? undefined : v;

export interface SurfaceHypothesis {
  roughness?: number;
  metallic?: number;
}

export interface SurfaceParams {
  roughness: number;
  metalness: number;
  basis: "hypothesis" | "display_default";
}

// Display defaults per shell kind. Never albedo claims: roughness/metalness
// only affect how light interacts, not the base colour.
const DEFAULTS: Record<ShellKind, { roughness: number; metalness: number }> = {
  floor: { roughness: 0.6, metalness: 0 },
  wall: { roughness: 0.9, metalness: 0 },
  ceiling: { roughness: 0.95, metalness: 0 },
  false_ceiling: { roughness: 0.95, metalness: 0 },
  ceiling_step: { roughness: 0.95, metalness: 0 },
  window_glass: { roughness: 0.05, metalness: 0 },
  window_frame: { roughness: 0.5, metalness: 0 },
  furniture: { roughness: 0.7, metalness: 0 },
};

export function surfaceParams(
  kind: ShellKind,
  hypothesis?: SurfaceHypothesis,
): SurfaceParams {
  const def = DEFAULTS[kind];
  const roughness = CLAMP(hypothesis?.roughness) ?? def.roughness;
  const metalness = CLAMP(hypothesis?.metallic) ?? def.metalness;
  const basis =
    (hypothesis && CLAMP(hypothesis.roughness) !== undefined) ||
    (hypothesis && CLAMP(hypothesis.metallic) !== undefined)
      ? "hypothesis"
      : "display_default";
  return { roughness, metalness: metalness, basis };
}
