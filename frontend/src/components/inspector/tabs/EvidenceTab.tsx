import { useState } from "react";
import { AlertTriangle, Camera, Check, FileSearch, Image as ImageIcon, Shield } from "lucide-react";
import type { CamerasPayload, Entity, WorldIR } from "@/types/worldir";
import type { EntityProvenance } from "@/lib/api/provenance";
import type { buildConfidenceFacets } from "@/lib/inspector/confidence-model";
import { buildEntityEvidenceGallery } from "@/lib/studio/evidence-gallery-model";
import { fmtConfidence, NOT_RECORDED, type buildEntityEvidence } from "@/lib/viewport/inspector-evidence-model";
import { buildIdentityEvidence } from "@/lib/viewport/identity-model";
import { ConfidenceBars, Disclosure, FactList, Muted, SectionTitle } from "../InspectorParts";

const PROVENANCE_WORDS: Record<string, string> = {
  OBSERVED: "Observed directly", RECONSTRUCTED: "Reconstructed from observations", INFERRED: "Inferred", PROCEDURAL: "Generated from rules", SYNTHESIZED: "Synthesised",
};

export function EvidenceTab({
  world,
  cameras,
  worldId,
  entity,
  title,
  evidence,
  facets,
  observations,
  provenance,
  provenanceFailed,
  previewImageId,
  setPreviewImageId,
  onTraceEvidence,
}: {
  world: WorldIR | null;
  cameras?: CamerasPayload | null;
  worldId: string;
  entity: Entity;
  title: string;
  evidence: ReturnType<typeof buildEntityEvidence>;
  facets: ReturnType<typeof buildConfidenceFacets>;
  observations: NonNullable<Entity["observations"]>;
  /** undefined = still loading */
  provenance: EntityProvenance | null | undefined;
  provenanceFailed: boolean;
  previewImageId: string | null;
  setPreviewImageId: (id: string | null) => void;
  onTraceEvidence?: (evidenceId: string) => void;
}) {
  const provenanceLoading = provenance === undefined;
  const photos = (provenance?.evidence ?? []).filter((ev) => ev.evidence_type === "photo");
  const otherEvidence = (provenance?.evidence ?? []).filter((ev) => ev.evidence_type !== "photo");
  return (
    <>
          <div className="space-y-5">
            <IdentityLine cp={entity.custom_properties} />
            {(() => {
              const gallery = buildEntityEvidenceGallery(entity, cameras);
              return (
                <section aria-label="WorldIR observations and camera links" data-testid="entity-evidence-gallery">
                  <SectionTitle>WorldIR Observations &amp; Camera Links</SectionTitle>
                  {gallery.length === 0 ? (
                    <Muted>No observation or camera associations recorded on this entity.</Muted>
                  ) : (
                    <ul className="space-y-1.5 text-[11px]">
                      {gallery.map((g) => (
                        <li
                          key={g.evidenceId}
                          className="flex items-center justify-between gap-2 rounded border border-[var(--border)] bg-[var(--bg-elevated)] px-2.5 py-1.5"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="truncate font-mono text-[var(--text-primary)]">{g.evidenceId}</span>
                              <span className="rounded border border-[var(--border)] px-1 text-[9px] text-[var(--text-tertiary)]">
                                {g.association.replace("_", " ")}
                              </span>
                            </div>
                            <p className="font-mono text-[10px] text-[var(--text-tertiary)]">
                              {g.hasCameraPose && g.cameraPositionM
                                ? `Cam (${g.cameraPositionM.map((n) => n.toFixed(2)).join(", ")})`
                                : "No registered camera pose"}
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
                  )}
                </section>
              );
            })()}
            <section aria-label="Supporting photographs">
              <SectionTitle>Supporting photographs</SectionTitle>
              {provenanceFailed ? (
                <Muted>Couldn&apos;t load the supporting photographs.</Muted>
              ) : provenanceLoading ? (
                <Muted>Looking for supporting photographs&hellip;</Muted>
              ) : photos.length === 0 ? (
                <Muted>{provenance?.reason || "No photographs are linked to this item."}</Muted>
              ) : (
                <>
                  {provenance?.trace_level === "session" && (
                    <p className="mb-2 text-[11px] text-[var(--text-tertiary)]">
                      Linked to the capture session this came from, not to a specific frame.
                    </p>
                  )}
                  <ul className="grid grid-cols-2 gap-3">
                    {photos.map((ev) => {
                      const big = previewImageId === ev.evidence_id;
                      return (
                        <li key={ev.evidence_id} className={`space-y-1 ${big ? "col-span-2" : ""}`}>
                          <button
                            type="button"
                            onClick={() => setPreviewImageId(big ? null : ev.evidence_id)}
                            aria-label={big ? "Shrink photo" : "Enlarge photo"}
                            className="block w-full cursor-pointer"
                          >
                            <PhotoThumb worldId={worldId} evidenceId={ev.evidence_id} name={ev.evidence_name} className={`w-full ${big ? "h-44" : "h-20"}`} />
                          </button>
                          <div className="flex items-center justify-between gap-2 text-[11px]">
                            <span className="truncate font-mono text-[var(--text-secondary)]" title={ev.evidence_name}>{ev.evidence_name}</span>
                            <div className="flex items-center gap-2">
                              {ev.mask_uri && (
                                <span className="rounded bg-[var(--accent)]/15 px-1 py-0.5 text-[9px] font-mono text-[var(--accent)]" title="Instance mask recorded">
                                  mask
                                </span>
                              )}
                              {onTraceEvidence && (
                                <button
                                  type="button"
                                  onClick={() => onTraceEvidence(ev.evidence_id)}
                                  title="Frame this camera in 3D"
                                  className="inline-flex items-center gap-1 text-[var(--text-secondary)] hover:text-[var(--accent)] cursor-pointer"
                                >
                                  <Camera className="h-3 w-3" />
                                  <span>Frame</span>
                                </button>
                              )}
                              <a
                                href={`/evidence/${ev.evidence_id}`}
                                onClick={() => onTraceEvidence?.(ev.evidence_id)}
                                className="shrink-0 text-[var(--accent)] hover:underline"
                              >
                                Open
                              </a>
                            </div>
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </>
              )}
              {otherEvidence.length > 0 && (
                <ul className="mt-3 space-y-1 text-[12px]">
                  {otherEvidence.map((ev) => (
                    <li key={ev.evidence_id} className="flex items-center justify-between gap-2">
                      <span className="truncate text-[var(--text-primary)]">{ev.evidence_name}</span>
                      <a href={`/evidence/${ev.evidence_id}`} onClick={() => onTraceEvidence?.(ev.evidence_id)} className="shrink-0 text-[var(--accent)] hover:underline">
                        Open {ev.evidence_type}
                      </a>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            {provenance?.association_decisions && provenance.association_decisions.length > 0 && (
              <section aria-label="Why is this one object?" data-testid="association-decisions" className="space-y-2">
                <SectionTitle>Why is this one object?</SectionTitle>
                <p className="text-[11px] text-[var(--text-tertiary)]">
                  Multi-view identity decisions linking 2D observations to this physical entity:
                </p>
                <div className="space-y-2">
                  {provenance.association_decisions.map((dec, i) => {
                    const hasConflict = Boolean(dec.candidates && dec.candidates.length > 1) || /conflict|ambig/i.test(dec.state);
                    return (
                    <div
                      key={dec.observation_id || i}
                      className="rounded border bg-[var(--bg-canvas)] p-2.5 text-[11px] space-y-1"
                      style={{ borderColor: hasConflict ? "var(--warning)" : "var(--border-subtle)" }}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="flex items-center gap-1.5 font-mono font-medium" style={{ color: hasConflict ? "var(--warning)" : "var(--accent)" }}>
                          {hasConflict && <AlertTriangle className="h-3 w-3" />}
                          {dec.state}
                        </span>
                        <span className="text-[var(--text-secondary)]">
                          {(dec.probability * 100).toFixed(1)}% match
                        </span>
                      </div>
                      <p className="text-[var(--text-primary)]">{dec.reason}</p>
                      {dec.candidates && dec.candidates.length > 1 && (
                        <div className="pt-1 text-[10px] text-[var(--text-secondary)]">
                          Competing candidates:{" "}
                          {dec.candidates.map(([cid, prob]) => `${cid} (${(prob * 100).toFixed(0)}%)`).join(", ")}
                        </div>
                      )}
                      {(dec.dist_m !== undefined && dec.dist_m !== null) && (
                        <div className="text-[10px] text-[var(--text-tertiary)] flex gap-3">
                          <span>Dist: {dec.dist_m.toFixed(3)}m</span>
                          {dec.iou3d !== undefined && dec.iou3d !== null && (
                            <span>3D IoU: {(dec.iou3d * 100).toFixed(1)}%</span>
                          )}
                        </div>
                      )}
                    </div>
                  );})}
                </div>
              </section>
            )}

      {evidence.isTarget && (
        <section className="space-y-2" aria-label={`Evidence for ${title}`} data-testid="entity-evidence">
          <SectionTitle>Evidence summary</SectionTitle>
          <FactList
            facts={[
              { label: "Confidence", value: fmtConfidence(evidence.confidence), muted: evidence.confidence === null },
              { label: "How it was derived", value: evidence.provenance ? PROVENANCE_WORDS[evidence.provenance] ?? evidence.provenance : NOT_RECORDED, muted: !evidence.provenance },
              { label: "Colour", value: evidence.colour.state === "measured" ? "Measured from photos" : "Not measured", muted: evidence.colour.state !== "measured" },
              { label: "Photos used", value: evidence.supportingViews.length ? evidence.supportingViews.join(", ") : NOT_RECORDED, muted: evidence.supportingViews.length === 0 },
            ]}
          />
          <p className="text-[11px] text-[var(--text-tertiary)]">
            {evidence.colour.basis}
            {evidence.colour.coverage !== null ? ` · ${Math.round(evidence.colour.coverage * 100)}% of the surface observed` : ""}
            {evidence.colour.hasTexture ? " · textured" : ""}
          </p>
        </section>
      )}
          </div>
      <section aria-label="Confidence">
        <SectionTitle>Confidence</SectionTitle>
        <ConfidenceBars facets={facets} />
        <p className="mt-2 text-[11px] text-[var(--text-tertiary)]">Grey means no confidence was recorded. It is not a score.</p>
      </section>
      <Disclosure title="Provenance details" testId="inspector-details">
        {/* Canonical Provenance Pipeline: ENTITY → EVIDENCE → SESSION → RECONSTRUCTION */}
        <div className="p-3 rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] space-y-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-secondary)] flex items-center justify-between">
            <span>Provenance Pipeline</span>
            <span className="font-mono text-[var(--accent)] text-[9px]">REAL DATA CHAIN</span>
          </div>
          <div className="flex items-center justify-between text-[10px] font-mono">
            <div className="flex flex-col items-center gap-1 text-center">
              <span className="w-2 h-2 rounded-full bg-[var(--accent)]" />
              <span className="text-[var(--text-primary)] font-semibold">ENTITY</span>
              <span className="text-[var(--text-tertiary)] max-w-[65px] truncate">{entity.id}</span>
            </div>
            <span className="text-[var(--text-tertiary)]">→</span>
            <div className="flex flex-col items-center gap-1 text-center">
              <span className="w-2 h-2 rounded-full bg-[var(--success)]" />
              <span className="text-[var(--text-primary)] font-semibold">EVIDENCE</span>
              <span className="text-[var(--text-tertiary)] max-w-[65px] truncate">
                {provenance?.evidence[0]?.evidence_name || (provenance?.trace_level === "none" ? "None" : "—")}
              </span>
            </div>
            <span className="text-[var(--text-tertiary)]">→</span>
            <div className="flex flex-col items-center gap-1 text-center">
              <span className="w-2 h-2 rounded-full bg-[var(--purple)]" />
              <span className="text-[var(--text-primary)] font-semibold">SESSION</span>
              <span className="text-[var(--text-tertiary)] max-w-[65px] truncate">
                {provenance?.source_session_ids?.[0] || (provenance?.trace_level === "none" ? "None" : "—")}
              </span>
            </div>
            <span className="text-[var(--text-tertiary)]">→</span>
            <div className="flex flex-col items-center gap-1 text-center">
              <span className="w-2 h-2 rounded-full bg-[var(--warning)]" />
              <span className="text-[var(--text-primary)] font-semibold">RECON</span>
              <span className="text-[var(--text-tertiary)] max-w-[65px] truncate">
                {String(world?.metadata?.reconstruction?.backend ?? "unrecorded")}
              </span>
            </div>
          </div>
        </div>

        {/* Observations: WHERE THIS CAME FROM */}
        {(
          <div className="space-y-2">
            <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)] flex items-center gap-1.5">
              <FileSearch className="w-3.5 h-3.5 text-[var(--warning)]" />
              <span>Observations ({observations.length})</span>
            </h4>
            {observations.length === 0 ? (
              <p className="text-[var(--text-tertiary)] italic">No explicit observations attached.</p>
            ) : (
              observations.map((obs) => (
                <div
                  key={obs.id}
                  className="p-3 rounded-lg border bg-[var(--bg-elevated)] space-y-2 text-[11px]"
                  style={{ borderColor: "var(--border)" }}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono font-medium text-[var(--accent)]">
                      {obs.sensor_type}
                    </span>
                    {obs.confidence != null && (
                      <span className="text-[var(--text-secondary)] font-mono-num">
                        {(obs.confidence * 100).toFixed(0)}% conf
                      </span>
                    )}
                  </div>
                  {obs.metadata && (
                    <div className="space-y-1 pt-1 border-t border-[var(--border-subtle)]">
                      {Object.entries(obs.metadata).map(([k, v]) => (
                        <div key={k} className="flex justify-between gap-2">
                          <span className="text-[var(--text-secondary)] truncate">{k}</span>
                          <span className="font-mono text-[var(--text-primary)] text-right truncate">
                            {typeof v === "number"
                              ? Number.isInteger(v)
                                ? v
                                : v.toFixed(3)
                              : String(v ?? "—")}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        )}

        {/* Provenance & Lineage */}
        {(
          <div className="space-y-2">
            <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)] flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5 text-[var(--success)]" />
              <span>Provenance & Lineage</span>
            </h4>
            <div
              className="p-3 rounded-lg border bg-[var(--bg-elevated)] space-y-2 text-[11px]"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Derivation</span>
                <span className="font-mono font-medium text-[var(--text-primary)]">
                  {entity.provenance || "Not recorded"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Source Session</span>
                <span className="text-[var(--text-primary)] font-mono">
                  {provenance?.source_session_ids?.join(", ") || "Unassigned"}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[var(--text-secondary)] shrink-0">WorldStore Version</span>
                <span className="text-[var(--accent)] font-mono break-all text-right">
                  {provenanceLoading ? "…" : provenance?.version_id ?? "Not compiled"}
                </span>
              </div>
              {entity.semantic_labels && entity.semantic_labels.length > 0 && (
                <div className="flex justify-between">
                  <span className="text-[var(--text-secondary)]">Semantic Labels</span>
                  <span className="font-mono text-[var(--text-primary)]">
                    {entity.semantic_labels.join(", ")}
                  </span>
                </div>
              )}
            </div>
          </div>
        )}
      </Disclosure>
    </>
  );
}

function IdentityLine({ cp }: { cp: Record<string, unknown> | undefined }) {
  const id = buildIdentityEvidence(cp);
  if (id.state === "not_recorded") return null;
  const ambiguous = id.state === "ambiguous";
  const Icon = ambiguous ? AlertTriangle : Check;
  return (
    <p
      role="status"
      className="flex items-center gap-1.5 text-[12px]"
      style={{ color: ambiguous ? "var(--warning)" : "var(--text-secondary)" }}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden />
      {id.text}
    </p>
  );
}

export function PhotoThumb({ worldId, evidenceId, name, className }: { worldId: string; evidenceId: string; name: string; className?: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return (
      <span className={`${className ?? ""} grid place-items-center rounded border border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-tertiary)]`}>
        <ImageIcon className="h-4 w-4" aria-label="Photo unavailable" />
      </span>
    );
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={`/api/worlds/${worldId}/evidence/${evidenceId}/image`}
      alt={`Photograph ${name}`}
      className={`${className ?? ""} rounded border border-[var(--border)] object-cover`}
      onError={() => setFailed(true)}
    />
  );
}
