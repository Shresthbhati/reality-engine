/**
 * IssuesTab (spec 36 §4): flags that need attention — low-confidence
 * measurements, uncalibrated geometry, and entities with no recorded
 * confidence. Grey means no confidence was recorded; it is not a score.
 */
"use client";

import { AlertTriangle, Info } from "lucide-react";
import { SectionTitle, Muted, FactList } from "../InspectorParts";
import { buildConfidenceFacets, readConfidence } from "@/lib/inspector/confidence-model";
import { anyUncalibrated } from "@/lib/inspector/entity-facts";
import type { Entity } from "@/types/worldir";
import type { WorldIR } from "@/types/worldir";
import type { CamerasPayload } from "@/types/worldir";

export interface IssuesTabProps {
  world: WorldIR | null;
  cameras: CamerasPayload | null;
  worldId: string;
  entity: Entity;
}

export function IssuesTab({ world, cameras, worldId, entity }: IssuesTabProps) {
  const entities = (world?.entities ?? {}) as Record<string, Entity>;
  const facets = buildConfidenceFacets(entity, entities);
  const materialReading = readConfidence(entity.custom_properties?.material_confidence);
  const conf = typeof entity.confidence === "number" && Number.isFinite(entity.confidence) ? entity.confidence : null;

  const issues: Array<{ title: string; detail: string; kind: "warn" | "info" }> = [];

  if (conf === null) {
    issues.push({ title: "No confidence recorded", detail: "This item has no measured confidence — treat all its values as unverified.", kind: "warn" });
  } else if (conf < 0.75) {
    issues.push({ title: "Low confidence", detail: `Confidence is ${Math.round(conf * 100)}% — values may change as more photos are added.`, kind: "warn" });
  }
  if (materialReading.tone === "low" || materialReading.tone === "unknown") {
    issues.push({ title: "Uncertain material", detail: "The material/colour was not confidently identified from the photos.", kind: "info" });
  }
  if (anyUncalibrated(entities)) {
    issues.push({ title: "Uncalibrated geometry", detail: "The world has no metric scale yet, so sizes are relative, not metres.", kind: "info" });
  }

  const lowFacets = facets.filter((f) => f.reading.ratio === null || f.reading.ratio < 0.5);
  if (lowFacets.length > 0) {
    issues.push({ title: "Facets without confidence", detail: lowFacets.map((f) => f.label).join(", ") + " have no recorded confidence.", kind: "warn" });
  }

  if (issues.length === 0) {
    return (
      <div className="space-y-2">
        <SectionTitle>Issues</SectionTitle>
        <Info className="h-4 w-4 shrink-0 text-[var(--success)]" />
        <Muted>No issues flagged on this item.</Muted>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <SectionTitle>Issues</SectionTitle>
      <ul className="space-y-2">
        {issues.map((issue, i) => (
          <li key={i} className="flex gap-2 rounded border border-[var(--border)] bg-[var(--bg-elevated)] px-2.5 py-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--warning)]" aria-hidden />
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1 text-xs font-semibold text-[var(--text-primary)]">
                {issue.title}
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--text-tertiary)]">{issue.detail}</p>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
