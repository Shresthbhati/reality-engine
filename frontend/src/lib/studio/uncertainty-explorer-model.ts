/**
 * Pure Uncertainty Explorer model (Workstream I).
 *
 * Identifies entities with low recorded confidence (< 0.5), missing geometry,
 * or conflicting hypotheses, explaining the exact reason without inventing scores.
 */
import type { WorldIR } from "@/types/worldir";

export interface UncertainEntityItem {
  id: string;
  label: string;
  type: string;
  confidence: number | null;
  missingGeometry: boolean;
  hasConflict: boolean;
  reasons: string[];
}

export function extractUncertainEntities(world: WorldIR | null | undefined): UncertainEntityItem[] {
  if (!world?.entities) return [];
  const out: UncertainEntityItem[] = [];

  for (const e of Object.values(world.entities)) {
    const t = String(e.type ?? "").toLowerCase();
    const isContainer = t === "building" || t === "storey" || t === "level" || t === "floor_level";
    const conf = typeof e.confidence === "number" && Number.isFinite(e.confidence) ? e.confidence : null;
    const missingGeometry = !isContainer && (!e.geometry_ids || e.geometry_ids.length === 0);

    const cp = (e.custom_properties ?? {}) as Record<string, unknown>;
    const hyps = cp.hypotheses as Record<string, { has_conflict?: boolean }> | undefined;
    const hasConflict = Boolean(
      hyps && typeof hyps === "object" && Object.values(hyps).some((h) => Boolean(h?.has_conflict)),
    );

    const reasons: string[] = [];
    if (conf !== null && conf < 0.5) reasons.push(`Low confidence (${Math.round(conf * 100)}%)`);
    if (missingGeometry) reasons.push("No geometry linked");
    if (hasConflict) reasons.push("Conflicting hypotheses");

    if (reasons.length > 0) {
      out.push({
        id: e.id,
        label: e.name || e.id,
        type: e.type,
        confidence: conf,
        missingGeometry,
        hasConflict,
        reasons,
      });
    }
  }

  return out.sort((a, b) => (a.confidence ?? 1) - (b.confidence ?? 1));
}
