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

/** A real WorldIR Material / captured-appearance record: only colour is observed; roughness/metallic are present only when something measured them. */
export interface RealSurfaceMaterial {
  /** Observed albedo (sRGB 0-1) from a WorldIR Material or captured appearance. Never a guess. */
  color_rgb?: [number, number, number];
  /** Measured PBR values. Absent means unknown: the display default is used and labelled as such. */
  roughness?: number;
  metalness?: number;
}

function isRgb01(v: unknown): v is [number, number, number] {
  return Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === "number" && Number.isFinite(n) && n >= 0 && n <= 1);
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

/** Observed water colour from a WorldIR Material record (captured appearance). Returns a default when unobserved. */
export function waterColorFromMaterial(material: unknown, defaultColor = 0x4a90c2): number {
  const m = material as { color_rgb?: unknown } | undefined;
  if (m && m.color_rgb && isRgb01(m.color_rgb)) {
    return new THREE.Color().setRGB(m.color_rgb[0], m.color_rgb[1], m.color_rgb[2], THREE.SRGBColorSpace).getHex();
  }
  return defaultColor;
}

/**
 * Lit (physically based) material for a surface; `evidence` = unlit, so evidence colours reach the screen exactly.
 * `base` holds only parameters every mesh material accepts (colour, map, opacity, side, alphaTest ...).
 * When `material.color_rgb` is supplied it is the observed albedo and overrides `base.color`;
 * roughness/metallic come only from `material` when measured, otherwise the kind default is used
 * and labelled `display_default` — never inferred from `class_name`/`surface_finish`.
 * The caller owns the result and must dispose it.
 */
export function surfaceMaterial(kind: ShellKind, base: THREE.MeshBasicMaterialParameters, evidence: boolean, material?: RealSurfaceMaterial): SurfaceMaterial {
  if (evidence) return new THREE.MeshBasicMaterial(base);
  const { roughness, metalness } = surfaceParams(kind, material);
  let color = base.color;
  if (material?.color_rgb && isRgb01(material.color_rgb)) {
    color = new THREE.Color().setRGB(material.color_rgb[0], material.color_rgb[1], material.color_rgb[2], THREE.SRGBColorSpace);
  }
  if (kind !== "window_glass") return new THREE.MeshStandardMaterial({ ...base, color, roughness, metalness });
  // no real transmission: it renders the scene a second time
  return new THREE.MeshPhysicalMaterial({ ...base, color, roughness, metalness, transmission: 0, transparent: true, depthWrite: false, opacity: Math.min(base.opacity ?? 1, GLASS_OPACITY) });
}
