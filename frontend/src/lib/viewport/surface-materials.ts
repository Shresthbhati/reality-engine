/**
 * How each surface of the 3D viewport reflects light.
 *
 * The values are for DRAWING ONLY: they are never written into the WorldIR and never shown in the Inspector as facts
 * about a material. No WebGL calls here, so Node contract tests can check it directly.
 */

import * as THREE from "three";
import type { ShellKind } from "./room-shell-model.ts";

export interface SurfaceParams {
  roughness: number;
  metalness: number;
  /** "hypothesis": at least one value came from the caller's material hypothesis; "display_default": neither did */
  basis: "hypothesis" | "display_default";
}

const DEFAULT_ROUGHNESS: Record<ShellKind, number> = {
  wall: 0.9,
  floor: 0.6,
  ceiling: 0.95,
  false_ceiling: 0.95,
  ceiling_step: 0.95,
  window_glass: 0.05,
  window_frame: 0.5,
  furniture: 0.9,
};

const GLASS_OPACITY = 0.25;

const unit = (v: unknown): v is number => typeof v === "number" && v >= 0 && v <= 1; // NaN fails both comparisons

export function surfaceParams(kind: ShellKind, hypothesis?: { roughness?: number; metallic?: number }): SurfaceParams {
  const r = hypothesis?.roughness;
  const m = hypothesis?.metallic;
  return {
    roughness: unit(r) ? r : DEFAULT_ROUGHNESS[kind],
    metalness: unit(m) ? m : 0,
    basis: unit(r) || unit(m) ? "hypothesis" : "display_default",
  };
}

export type SurfaceMaterial = THREE.MeshStandardMaterial | THREE.MeshBasicMaterial;

/**
 * Lit (physically based) material for a surface; `evidence` = unlit, so evidence colours reach the screen exactly.
 * `base` holds only parameters every mesh material accepts (colour, map, opacity, side, alphaTest ...).
 * The caller owns the result and must dispose it.
 */
export function surfaceMaterial(kind: ShellKind, base: THREE.MeshBasicMaterialParameters, evidence: boolean): SurfaceMaterial {
  if (evidence) return new THREE.MeshBasicMaterial(base);
  const { roughness, metalness } = surfaceParams(kind);
  if (kind !== "window_glass") return new THREE.MeshStandardMaterial({ ...base, roughness, metalness });
  // no real transmission: it renders the scene a second time
  return new THREE.MeshPhysicalMaterial({
    ...base, roughness, metalness, transmission: 0, transparent: true, depthWrite: false,
    opacity: Math.min(base.opacity ?? 1, GLASS_OPACITY),
  });
}
