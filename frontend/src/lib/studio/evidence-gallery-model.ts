/**
 * Pure Evidence-to-Geometry Gallery model (Workstream E).
 *
 * Collects real evidence references from an entity's observations,
 * supporting_evidence_ids, and appearance.views_used, cross-referencing
 * registered camera poses without inventing missing associations.
 */
import type { CamerasPayload, Entity } from "@/types/worldir";

export type EvidenceAssociationKind = "direct_observation" | "supporting_ref" | "appearance_view";

export interface EntityEvidenceGalleryItem {
  evidenceId: string;
  association: EvidenceAssociationKind;
  sensorType: string | null;
  confidence: number | null;
  hasCameraPose: boolean;
  cameraPositionM: [number, number, number] | null;
}

export function buildEntityEvidenceGallery(
  entity: Entity | null | undefined,
  cameras: CamerasPayload | null | undefined,
): EntityEvidenceGalleryItem[] {
  if (!entity) return [];

  const camByEvidence = new Map<string, [number, number, number]>();
  for (const c of cameras?.cameras ?? []) {
    const key = c.evidence_id || c.id;
    if (key && Array.isArray(c.position_m) && c.position_m.length === 3) {
      camByEvidence.set(key, c.position_m);
    }
  }

  const byId = new Map<string, EntityEvidenceGalleryItem>();

  for (const obs of entity.observations ?? []) {
    const id = obs.id;
    if (!id) continue;
    const pose = camByEvidence.get(id) ?? null;
    const conf =
      typeof obs.confidence === "number" && Number.isFinite(obs.confidence)
        ? obs.confidence
        : typeof obs.uncertainty?.confidence === "number" && Number.isFinite(obs.uncertainty.confidence)
        ? obs.uncertainty.confidence
        : null;
    byId.set(id, {
      evidenceId: id,
      association: "direct_observation",
      sensorType: obs.sensor_type ?? null,
      confidence: conf,
      hasCameraPose: pose !== null,
      cameraPositionM: pose,
    });
  }

  const cp = (entity.custom_properties ?? {}) as Record<string, unknown>;
  const supporting = Array.isArray(cp.supporting_evidence_ids) ? cp.supporting_evidence_ids : [];
  for (const rawId of supporting) {
    if (typeof rawId !== "string" || !rawId.trim() || byId.has(rawId)) continue;
    const pose = camByEvidence.get(rawId) ?? null;
    byId.set(rawId, {
      evidenceId: rawId,
      association: "supporting_ref",
      sensorType: null,
      confidence: null,
      hasCameraPose: pose !== null,
      cameraPositionM: pose,
    });
  }

  const appearance = cp.appearance as { views_used?: unknown } | undefined;
  const viewsUsed = Array.isArray(appearance?.views_used) ? appearance.views_used : [];
  for (const rawId of viewsUsed) {
    if (typeof rawId !== "string" || !rawId.trim() || byId.has(rawId)) continue;
    const pose = camByEvidence.get(rawId) ?? null;
    byId.set(rawId, {
      evidenceId: rawId,
      association: "appearance_view",
      sensorType: "rgb_camera",
      confidence: null,
      hasCameraPose: pose !== null,
      cameraPositionM: pose,
    });
  }

  return Array.from(byId.values());
}
