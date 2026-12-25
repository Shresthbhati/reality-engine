/**
 * MeasurementsTab (spec 36 §4): the recorded measurements — dimension rows,
 * the 3D bounding box when nothing is recorded, and confidence facets per
 * facet (position, size, material). Grey means no confidence was recorded;
 * it is not a score.
 */
"use client";

import { SectionTitle, Muted, DimensionRows, ConfidenceBars, FactList } from "../InspectorParts";
import { buildEntityEvidence } from "@/lib/viewport/inspector-evidence-model";
import { primaryDimensionRows, allDimensionRows, anyUncalibrated, geometryUnitContext, fmtValue } from "@/lib/inspector/entity-facts";
import { buildConfidenceFacets } from "@/lib/inspector/confidence-model";
import type { Entity } from "@/types/worldir";
import type { WorldIR } from "@/types/worldir";
import type { CamerasPayload } from "@/types/worldir";

export interface MeasurementsTabProps {
  world: WorldIR | null;
  cameras: CamerasPayload | null;
  worldId: string;
  entity: Entity;
  onCommitCorrection?: (entityId: string, changes: Record<string, unknown>, commitMessage: string) => Promise<unknown>;
  onSelectEntity: (id: string | null) => void;
}

export function MeasurementsTab({
  world,
  cameras,
  worldId,
  entity,
  onCommitCorrection,
  onSelectEntity,
}: MeasurementsTabProps) {
  const entities = (world?.entities ?? {}) as Record<string, Entity>;
  const evidence = buildEntityEvidence(entity);
  const facets = buildConfidenceFacets(entity, entities);
  const dimRows = primaryDimensionRows(entity, evidence.dimensions);
  const allRows = allDimensionRows(entity, evidence.dimensions);
  const geometry = entity.geometry_ids?.[0] ? world?.geometries?.[entity.geometry_ids[0]] ?? null : null;
  const geomUnits = geometryUnitContext(geometry, world);
  const extentDimensions = geometry?.bounds_min && geometry?.bounds_max ? {
    x: Math.abs(geometry.bounds_max.x - geometry.bounds_min.x),
    y: Math.abs(geometry.bounds_max.y - geometry.bounds_min.y),
    z: Math.abs(geometry.bounds_max.z - geometry.bounds_min.z),
  } : null;

  return (
    <div className="space-y-5">
      <section aria-label="Dimensions">
        {dimRows.length > 0 ? (
          <>
            <DimensionRows rows={dimRows} onCorrect={() => onCommitCorrection?.(entity.id, {}, "")} />
            {dimRows.some((r) => (r.unit ?? "").startsWith("model_units")) && (
              <p className="mt-3 text-[11px] leading-relaxed text-[var(--text-tertiary)]">
                These sizes are in model units: the world has no metric scale yet, so they are not metres.
              </p>
            )}
          </>
        ) : extentDimensions ? (
          <div className="space-y-2">
            <Muted>No dimensions are recorded for this item. Its 3D box measures:</Muted>
            <FactList
              facts={[
                { label: "Box width", value: `${extentDimensions.x.toFixed(2)}` },
                { label: "Box depth", value: `${extentDimensions.y.toFixed(2)}` },
                { label: "Box height", value: `${extentDimensions.z.toFixed(2)}` },
              ]}
            />
            <Muted>Taken from the model geometry, not from a recorded measurement.</Muted>
          </div>
        ) : (
          <Muted>No dimensions are recorded for this item.</Muted>
        )}
      </section>

      <section aria-label="Confidence">
        <SectionTitle>Confidence</SectionTitle>
        <ConfidenceBars facets={facets} />
        <p className="mt-2 text-[11px] text-[var(--text-tertiary)]">Grey means no confidence was recorded. It is not a score.</p>
        {anyUncalibrated(entities) && (
          <p className="mt-2 text-[11px] text-[var(--warning)]">
            Some sizes come from an uncalibrated model; treat them as relative only.
          </p>
        )}
      </section>

      <section aria-label="Geometry units">
        <SectionTitle>Units</SectionTitle>
        <p className="text-[11px] text-[var(--text-secondary)]">
          {geomUnits ? `${geomUnits.unitLabel} (${geomUnits.lengthUnits})` : "Not calibrated — sizes above are in model units."}
        </p>
      </section>

      {allRows.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-tertiary)]">Every recorded dimension</h4>
          <FactList
            facts={allRows.map((r) => ({ label: r.label, value: fmtValue(r.value, r.unit) }))}
          />
        </div>
      )}
    </div>
  );
}
