import { Box, Check, Download, Link2, Maximize2, Workflow } from "lucide-react";
import type { Entity, WorldIR } from "@/types/worldir";
import type { ExtractedAssetDto } from "@/lib/api/worlds";
import type { EntityEvidenceRef } from "@/lib/api/provenance";
import { readConfidence, TONE_TOKEN } from "@/lib/inspector/confidence-model";
import { displayName, type Fact, type materialSwatches } from "@/lib/inspector/entity-facts";
import { ChipGroup, Disclosure, EntityChip, FactList, KV, MaterialCards, Muted, PartsTree } from "../InspectorParts";
import { InspectorAttributes } from "../InspectorAttributes";
import { InspectorContainerInterior, isContainerEntity } from "../InspectorContainerInterior";
import { PhotoThumb } from "./EvidenceTab";

export function PropertiesTab({
  world,
  worldId,
  version,
  entity,
  entities,
  photo,
  overviewFacts,
  linked,
  swatches,
  materialReading,
  parentEntity,
  childrenList,
  versionLabel,
  position,
  volume,
  asset: { extracting, extractedAsset, extractError, onExtract },
  onFocusEntity,
  onSelectEntity,
  onCommitCorrection,
}: {
  world: WorldIR | null;
  worldId: string;
  version?: string;
  entity: Entity;
  entities: Record<string, Entity>;
  photo?: EntityEvidenceRef;
  overviewFacts: Fact[];
  linked: Array<{ title: string; ids: string[] }>;
  swatches: ReturnType<typeof materialSwatches>;
  materialReading: ReturnType<typeof readConfidence>;
  parentEntity: Entity | null;
  childrenList: Entity[];
  versionLabel: string;
  position: string;
  volume: string;
  asset: { extracting: boolean; extractedAsset: ExtractedAssetDto | null; extractError: string | null; onExtract: () => void };
  onFocusEntity: (id: string) => void;
  onSelectEntity: (id: string | null) => void;
  onCommitCorrection?: Parameters<typeof InspectorContainerInterior>[0]["onCommitCorrection"];
}) {
  const relationships = entity.relationships || [];
  return (
    <>
      <div className="space-y-5">
        {/* Standalone Asset Extraction Card (T-2.6) */}
        <div className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-3 space-y-2.5" data-testid="extract-asset-card">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-medium text-[12px] text-[var(--text-primary)]">
              <Box className="w-3.5 h-3.5 text-[var(--accent)]" />
              <span>Reusable Asset</span>
            </span>
            {extractedAsset ? (
              <span className="text-[11px] font-mono text-[var(--success)] flex items-center gap-1">
                <Check className="w-3 h-3" /> Extracted
              </span>
            ) : (
              <button
                type="button"
                onClick={onExtract}
                disabled={extracting}
                className="px-2.5 py-1 rounded bg-[var(--accent)] text-on-accent hover:bg-[var(--accent-hover)] font-medium text-[11px] transition-colors cursor-pointer disabled:opacity-50 flex items-center gap-1.5"
              >
                {extracting ? "Extracting..." : "Extract as asset"}
              </button>
            )}
          </div>
          {extractedAsset && (
            <div className="space-y-1.5 pt-1 border-t border-[var(--border)] text-[11px]">
              <div className="flex justify-between text-[var(--text-secondary)]">
                <span>Asset ID:</span>
                <span className="font-mono text-[var(--text-primary)]">{extractedAsset.id}</span>
              </div>
              <div className="flex justify-between text-[var(--text-secondary)]">
                <span>Dimensions:</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {extractedAsset.dimensions.width_m}m × {extractedAsset.dimensions.depth_m}m × {extractedAsset.dimensions.height_m}m
                </span>
              </div>
              <a
                href={extractedAsset.download_url}
                download
                className="mt-2 w-full py-1.5 rounded font-medium text-[11px] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] border border-[var(--border)] text-[var(--accent)] transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3 h-3" />
                <span>Download GLB (.glb)</span>
              </a>
            </div>
          )}
          {extractError && (
            <p className="text-[11px] text-[var(--error)] font-mono">{extractError}</p>
          )}
        </div>
        <div className="flex items-start gap-3">
          {photo && <PhotoThumb worldId={worldId} evidenceId={photo.evidence_id} name={photo.evidence_name} className="h-24 w-24 shrink-0" />}
          <div className="min-w-0 flex-1">
            {overviewFacts.length > 0 ? <FactList facts={overviewFacts} /> : <Muted>No measurements are recorded for this item.</Muted>}
          </div>
        </div>

        <InspectorAttributes entity={entity} worldId={worldId} version={version} />

        <PartsTree rootId={entity.id} entities={entities} onSelect={onFocusEntity} />

        {isContainerEntity(entity) && (
          <InspectorContainerInterior
            entity={entity}
            entities={entities}
            onCommitCorrection={onCommitCorrection}
            onSelectEntity={(id) => onFocusEntity(id)}
          />
        )}

        {linked.map((l) => (
          <ChipGroup key={l.title} title={l.title}>
            {l.ids.map((id) => (
              <EntityChip key={id} label={displayName(entities[id])} hint={`Show ${displayName(entities[id])}`} onClick={() => onFocusEntity(id)} />
            ))}
          </ChipGroup>
        ))}

      </div>
      <section aria-label="Materials">
        {swatches.length > 0 ? (
          <MaterialCards swatches={swatches} confidenceLabel={materialReading.label} confidenceToken={TONE_TOKEN[materialReading.tone]} />
        ) : (
          <Muted>No colour or material is recorded for this item.</Muted>
        )}
      </section>
      <Disclosure title="Details" testId="inspector-details">
        <div className="space-y-2">
          <KV k="Identifier" v={entity.id} wrap />
          <KV k="Type" v={entity.type} />
          <KV k="How it was derived" v={entity.provenance || "Not recorded"} />
          <KV
            k="Parent"
            v={
              entity.parent_id ? (
                <button type="button" onClick={() => onFocusEntity(entity.parent_id!)} className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline cursor-pointer" title={`Show parent: ${entity.parent_id}`}>
                  <Link2 className="h-3 w-3" aria-hidden />
                  {parentEntity?.name || entity.parent_id}
                </button>
              ) : (
                "None"
              )
            }
          />
          <KV k="Children" v={childrenList.length > 0 ? childrenList.map((c) => c.name || c.id).slice(0, 4).join(", ") + (childrenList.length > 4 ? ` +${childrenList.length - 4}` : "") : "None"} />
          <KV k="Coordinate frame" v={String(world?.coordinate_frame || world?.coordinate_system || "Not recorded")} />
          <KV k="World version" v={versionLabel} wrap />
          <KV k="Position (XYZ)" v={position} />
          <KV k="Bounding volume" v={volume} />
          {entity.semantic_labels && entity.semantic_labels.length > 0 && <KV k="Labels" v={entity.semantic_labels.join(", ")} />}
          {Array.isArray(entity.custom_properties?.evidence_plane_ids) && (
            <KV k="Fitted from" v={`${(entity.custom_properties.evidence_plane_ids as unknown[]).length} surface patch(es)`} />
          )}
        </div>
        {/* Spatial Topology Graph Section */}
        {(
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)] flex items-center gap-1.5">
                <Workflow className="w-3.5 h-3.5 text-[var(--accent)]" />
                <span>Spatial Topology Graph</span>
              </h4>
              <span className="text-[10px] text-[var(--text-tertiary)] font-mono">
                {relationships.length} connections
              </span>
            </div>

            <div
              className="p-3 rounded-lg border bg-[var(--bg-elevated)] space-y-2 text-[11px]"
              style={{ borderColor: "var(--border)" }}
            >
              {relationships.length === 0 ? (
                <p className="text-[var(--text-tertiary)] italic">No topological relationships recorded in WorldIR.</p>
              ) : (
                <div className="space-y-1.5">
                  {relationships.map((rel: { predicate?: string; kind?: string; type?: string; target_entity_id?: string; target_id?: string }, idx) => {
                    const targetId = String(rel.target_entity_id || rel.target_id || "");
                    const targetEnt = world?.entities?.[targetId];
                    const relKind = String(rel.kind || rel.type || "rel").toLowerCase();

                    return (
                      <button
                        type="button"
                        key={idx}
                        disabled={!targetId}
                        onClick={() => targetId && onSelectEntity(targetId)}
                        className="w-full text-left group p-1.5 rounded bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] transition-colors flex items-center justify-between font-mono cursor-pointer disabled:cursor-default disabled:hover:border-[var(--border)]"
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="text-[9px] px-1 py-0.2 rounded bg-[var(--warning)]/15 text-[var(--warning)] uppercase font-semibold">
                            {relKind}
                          </span>
                          <span className="text-[var(--text-primary)] group-hover:text-[var(--text-primary)] truncate">
                            {targetEnt?.name || targetId || "unknown"}
                          </span>
                        </div>
                        <div className="flex items-center gap-1 text-[10px] text-[var(--text-tertiary)] shrink-0">
                          {targetEnt && <span className="capitalize">{targetEnt.type}</span>}
                          <Maximize2 className="w-3 h-3 text-[var(--text-tertiary)] group-hover:text-[var(--accent)]" />
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}
      </Disclosure>
    </>
  );
}
