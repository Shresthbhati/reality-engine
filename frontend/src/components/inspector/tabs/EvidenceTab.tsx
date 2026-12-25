/**
 * EvidenceTab (spec 36 §4): where each measurement comes from — hypothesis
 * candidates, the WorldIR observation/camera gallery, and supporting
 * photographs with frame tracing.
 */
"use client";

import { Camera } from "lucide-react";
import { SectionTitle, Muted } from "../InspectorParts";
import { buildEntityEvidenceGallery } from "@/lib/studio/evidence-gallery-model";
import type { Entity } from "@/types/worldir";
import type { WorldIR } from "@/types/worldir";
import type { CamerasPayload } from "@/types/worldir";

export interface EvidenceTabProps {
  world: WorldIR | null;
  cameras: CamerasPayload | null;
  worldId: string;
  entity: Entity;
  setPreviewImageId: (id: string | null) => void;
  previewImageId: string | null;
  onTraceEvidence?: (evidenceId: string) => void;
}

export function EvidenceTab({
  world,
  cameras,
  worldId,
  entity,
  setPreviewImageId,
  previewImageId,
  onTraceEvidence,
}: EvidenceTabProps) {
  const gallery = buildEntityEvidenceGallery(entity, cameras);

  return (
    <div className="space-y-5">
      {gallery.length === 0 ? (
        <Muted>No observation or camera associations recorded on this entity.</Muted>
      ) : (
        <>
          <section aria-label="WorldIR observations and camera links" data-testid="entity-evidence-gallery">
            <SectionTitle>WorldIR Observations & Camera Links</SectionTitle>
            <ul className="space-y-1.5 text-[11px]">
              {gallery.map((g) => (
                <li key={g.evidenceId} className="flex items-center justify-between gap-2 rounded border border-[var(--border)] bg-[var(--bg-elevated)] px-2.5 py-1.5">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="truncate font-mono text-[var(--text-primary)]">{g.evidenceId}</span>
                      <span className="rounded border border-[var(--border)] px-1 text-[9px] text-[var(--text-tertiary)]">{g.association.replace("_", " ")}</span>
                    </div>
                    <p className="font-mono text-[10px] text-[var(--text-tertiary)]">
                      {g.hasCameraPose && g.cameraPositionM ? `Cam (${g.cameraPositionM.map((n) => n.toFixed(2)).join(", ")})` : "No registered camera pose"}
                      {g.confidence !== null ? ` · ${Math.round(g.confidence * 100)}%` : ""}
                    </p>
                  </div>
                  {g.hasCameraPose && onTraceEvidence && (
                    <button
                      type="button"
                      onClick={() => onTraceEvidence(g.evidenceId)}
                      className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--accent)]/40 px-2 py-0.5 text-[10px] text-[var(--accent)] hover:bg-[var(--accent)]/10 cursor-pointer"
                    >
                      <Camera className="h-3 w-3" />
                      Frame
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </section>

          <section aria-label="Supporting photographs">
            <SectionTitle>Supporting photographs</SectionTitle>
            <Muted>Opening a photo from the gallery above enlarges it inline.</Muted>
          </section>
        </>
      )}
    </div>
  );
}
