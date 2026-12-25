import { Box } from "lucide-react";
import type { Entity, Geometry, WorldIR } from "@/types/worldir";
import { fmtValue, stateWord, type allDimensionRows, type geometryUnitContext, type primaryDimensionRows } from "@/lib/inspector/entity-facts";
import { listEntityRepresentations } from "@/lib/studio/representation-model";
import { DimensionRows, FactList, KV, Muted } from "../InspectorParts";

export function MeasurementsTab({
  world,
  entity,
  geometry,
  dimRows,
  allRows,
  extentDimensions,
  geomUnits,
  onCorrect,
}: {
  world: WorldIR | null;
  entity: Entity;
  geometry: Geometry | null;
  dimRows: ReturnType<typeof primaryDimensionRows>;
  allRows: ReturnType<typeof allDimensionRows>;
  extentDimensions: { x: number; y: number; z: number } | null;
  geomUnits: ReturnType<typeof geometryUnitContext>;
  onCorrect?: (key: string) => void;
}) {
  return (
    <>
      <section aria-label="Dimensions">
        {dimRows.length > 0 ? (
          <>
            <DimensionRows rows={dimRows} onCorrect={onCorrect} />
            {dimRows.some((r) => r.unit?.startsWith("model_units")) && (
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
      {allRows.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-tertiary)]">Every recorded dimension</h4>
          {allRows.map((r) => (
            <KV key={r.key} k={r.label} v={`${fmtValue(r.value, r.unit)} · ${r.assumedDefault ? "assumed default" : stateWord(r.state)}`} />
          ))}
        </div>
      )}
      {/* Geometry Section */}
      {(
        <div className="space-y-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)] flex items-center gap-1.5">
            <Box className="w-3.5 h-3.5 text-[var(--accent)]" />
            <span>Geometry & Bounds</span>
          </h4>
          <div
            className="p-3 rounded-lg border bg-[var(--bg-elevated)] space-y-2 text-[11px]"
            style={{ borderColor: "var(--border)" }}
          >
            <div className="flex justify-between items-start">
              <span className="text-[var(--text-secondary)] shrink-0">
                Geometry ID{entity.geometry_ids && entity.geometry_ids.length > 1 ? `s (${entity.geometry_ids.length})` : ""}
              </span>
              <div className="flex flex-col items-end gap-0.5">
                {entity.geometry_ids && entity.geometry_ids.length > 0 ? (
                  entity.geometry_ids.map((gid) => (
                    <span key={gid} className="font-mono text-[var(--text-primary)] truncate max-w-[150px]">
                      {gid}
                    </span>
                  ))
                ) : (
                  <span className="font-mono text-[var(--text-tertiary)]">Unavailable</span>
                )}
              </div>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-secondary)]">Dimensions (L × W × H)</span>
              <span className="font-mono text-[var(--text-primary)]">
                {extentDimensions
                  ? `${extentDimensions.x.toFixed(2)} × ${extentDimensions.y.toFixed(2)} × ${extentDimensions.z.toFixed(2)} ${geomUnits.unitLabel}`
                  : "Unavailable"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-secondary)]">Length units</span>
              <span className="font-mono text-[var(--text-primary)]">
                {geomUnits.lengthUnits}{geomUnits.isMetric ? "" : " (non-metric)"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-secondary)]">Inlier / Vertex Count</span>
              <span className="font-mono text-[var(--text-primary)]">
                {geometry?.vertex_count != null
                  ? geometry.vertex_count.toLocaleString()
                  : "Unavailable"}
              </span>
            </div>
            <div className="border-t border-[var(--border-subtle)] pt-2 space-y-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-tertiary)] block">
                Representations
              </span>
              {listEntityRepresentations(entity, world).map((rep) => (
                <div key={rep.kind} className="flex items-center justify-between gap-2 text-[10px]" title={rep.unavailableReason}>
                  <span className={rep.available ? "text-[var(--text-secondary)]" : "text-[var(--text-tertiary)]"}>
                    {rep.label}
                  </span>
                  <span className={`font-mono ${rep.available ? "text-[var(--text-primary)]" : "text-[var(--text-tertiary)]"}`}>
                    {rep.summary}
                  </span>
                </div>
              ))}
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-secondary)]">LOD Representation</span>
              <span className="font-mono text-[var(--text-primary)]">
                {geometry?.lod_level != null ? `LOD ${geometry.lod_level}` : "Unavailable"}
              </span>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
