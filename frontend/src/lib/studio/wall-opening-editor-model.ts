/**
 * Pure model for Wall, Floor & Opening Corrections (Workstream D).
 *
 * Validates opening host-wall relationships, wall thickness/height adjustments,
 * and builds backend correction payloads without inventing architectural dimensions.
 */
import type { Entity, WorldIR } from "@/types/worldir";

export interface HostWallOption {
  id: string;
  label: string;
}

export interface OpeningHostValidation {
  valid: boolean;
  error: string | null;
}

export function listHostWallOptions(world: WorldIR | null | undefined): HostWallOption[] {
  if (!world?.entities) return [];
  return Object.values(world.entities)
    .filter((e) => String(e.type ?? "").toLowerCase() === "wall")
    .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .map((w) => ({ id: w.id, label: w.name || w.id }));
}

export function validateOpeningHost(
  opening: Entity,
  newHostWallId: string,
  world: WorldIR | null | undefined,
): OpeningHostValidation {
  if (!newHostWallId || !newHostWallId.trim()) {
    return { valid: false, error: "Select a host wall." };
  }
  if (newHostWallId === opening.id) {
    return { valid: false, error: "An opening cannot host itself." };
  }
  const host = world?.entities?.[newHostWallId];
  if (!host) {
    return { valid: false, error: `Host wall '${newHostWallId}' does not exist in this WorldIR.` };
  }
  if (String(host.type ?? "").toLowerCase() !== "wall") {
    return { valid: false, error: `Entity '${newHostWallId}' is '${host.type}', not a wall.` };
  }
  return { valid: true, error: null };
}

export function buildOpeningHostCorrectionPayload(
  opening: Entity,
  newHostWallId: string,
  world: WorldIR | null | undefined,
): Record<string, unknown> {
  const check = validateOpeningHost(opening, newHostWallId, world);
  if (!check.valid) {
    throw new Error(check.error || "Invalid opening host wall.");
  }
  return {
    host_wall_id: newHostWallId,
  };
}

export function validateWallDimensions(params: { thicknessM?: number | null; heightM?: number | null }): {
  valid: boolean;
  errors: string[];
} {
  const errors: string[] = [];
  if (params.thicknessM !== undefined && params.thicknessM !== null) {
    if (!Number.isFinite(params.thicknessM) || params.thicknessM <= 0 || params.thicknessM > 5) {
      errors.push("Wall thickness must be > 0 and <= 5.0.");
    }
  }
  if (params.heightM !== undefined && params.heightM !== null) {
    if (!Number.isFinite(params.heightM) || params.heightM <= 0 || params.heightM > 50) {
      errors.push("Wall height must be > 0 and <= 50.0.");
    }
  }
  return { valid: errors.length === 0, errors };
}
