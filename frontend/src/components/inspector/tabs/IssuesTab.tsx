import { AlertTriangle, Check, Sparkles } from "lucide-react";
import type { Entity } from "@/types/worldir";
import type { EntityKind } from "@/lib/inspector/entity-facts";
import type { DomainHypothesesEvidence } from "@/lib/viewport/inspector-evidence-model";
import { SectionTitle } from "../InspectorParts";

/** Entities with recorded confidence below this are flagged in the inspector. */
const LOW_CONFIDENCE_THRESHOLD = 0.5;

export function IssuesTab({
  entity,
  kind,
  conf,
  hypotheses,
}: {
  entity: Entity;
  kind: EntityKind;
  conf: number | null;
  hypotheses: DomainHypothesesEvidence[];
}) {
  return (
    <>
      {(kind === "window" || kind === "door") && conf !== null && conf < 0.5 && (
        <p className="flex items-start gap-1.5 text-[12px] text-[var(--warning)]">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
          <span>Not enough evidence to be sure this is a {kind} (the depth fit was weak or the frame was hidden).</span>
        </p>
      )}
      <HypothesesSection hypotheses={hypotheses} />
      {/* Uncertainty */}
      {(
        <div className="space-y-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)] flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-[var(--warning)]" />
            <span>Uncertainty Model</span>
          </h4>
          <div
            className="p-3 rounded-lg border bg-[var(--bg-elevated)] space-y-2 text-[11px]"
            style={{ borderColor: "var(--border)" }}
          >
            <div className="flex justify-between">
              <span className="text-[var(--text-secondary)]">Certainty Score</span>
              <span className="font-mono text-[var(--text-primary)]">
                {conf !== null ? `${conf.toFixed(3)} (${(conf * 100).toFixed(1)}%)` : "Not available"}
              </span>
            </div>
            {conf !== null && (
              <div
                role="meter"
                aria-label="Entity confidence"
                aria-valuemin={0}
                aria-valuemax={1}
                aria-valuenow={conf}
                className="h-1.5 rounded bg-elevated overflow-hidden"
              >
                <div
                  className="h-full"
                  style={{
                    width: `${Math.min(1, Math.max(0, conf)) * 100}%`,
                    background: conf < LOW_CONFIDENCE_THRESHOLD ? "var(--warning)" : "var(--success)",
                  }}
                />
              </div>
            )}
            {conf !== null && conf < LOW_CONFIDENCE_THRESHOLD && (
              <div className="text-[10px] text-warning flex items-center gap-1">
                <AlertTriangle className="w-3 h-3" />
                Low confidence (below {LOW_CONFIDENCE_THRESHOLD * 100}%) - treat as unverified.
              </div>
            )}
            {typeof entity.uncertainty?.confidence === "number" && entity.uncertainty.confidence !== conf && (
              <div className="flex justify-between">
                <span className="text-fg-muted">Uncertainty Record</span>
                <span className="font-mono text-fg">
                  {(entity.uncertainty.confidence * 100).toFixed(1)}%
                </span>
              </div>
            )}
            {typeof entity.uncertainty?.note === "string" && entity.uncertainty.note && (
              <div className="text-[10px] text-fg-muted">Note: {entity.uncertainty.note}</div>
            )}
            {typeof (entity.custom_properties?.inlier_fraction ?? entity.custom_properties?.inlier_ratio) === "number" && (
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Inlier Fraction</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {(Number(entity.custom_properties?.inlier_fraction ?? entity.custom_properties?.inlier_ratio) * 100).toFixed(1)}%
                </span>
              </div>
            )}
            {typeof (entity.custom_properties?.residual_m ?? entity.custom_properties?.fit_residual_m) === "number" && (
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Fit Residual</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {(Number(entity.custom_properties?.residual_m ?? entity.custom_properties?.fit_residual_m) * 1000).toFixed(1)} mm
                </span>
              </div>
            )}
            {typeof entity.custom_properties?.uncertainty_sigma_m === "number" && (
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Spatial StdDev (σ)</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {(Number(entity.custom_properties?.uncertainty_sigma_m) * 100).toFixed(2)} cm
                </span>
              </div>
            )}
            {entity.custom_properties?.inlier_fraction === undefined &&
              entity.custom_properties?.inlier_ratio === undefined &&
              entity.custom_properties?.residual_m === undefined &&
              entity.custom_properties?.fit_residual_m === undefined &&
              entity.custom_properties?.uncertainty_sigma_m === undefined && (
                <div className="text-[10px] text-[var(--text-tertiary)] pt-1 border-t border-[var(--border-subtle)]">
                  No spatial covariance matrix or residual metrics recorded for this entity.
                </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}

function HypothesesSection({ hypotheses }: { hypotheses: DomainHypothesesEvidence[] }) {
  if (!hypotheses || hypotheses.length === 0) return null;
  return (
    <section aria-label="Alternative interpretations" className="space-y-2">
      <SectionTitle>Alternative Interpretations</SectionTitle>
      <div className="space-y-2.5">
        {hypotheses.map((dom) => (
          <div
            key={dom.domain}
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 text-[12px]"
          >
            <div className="flex items-center justify-between pb-1.5 border-b border-[var(--border-subtle)]">
              <span className="font-medium capitalize text-[var(--text-primary)]">{dom.domain} candidates</span>
              {dom.hasConflict && (
                <span className="inline-flex items-center gap-1 rounded bg-warning-subtle px-1.5 py-0.5 text-[10px] font-medium text-warning">
                  <AlertTriangle className="h-3 w-3" />
                  Conflict
                </span>
              )}
            </div>
            <ul className="mt-2 space-y-1.5">
              {dom.candidates.map((cand) => (
                <li
                  key={cand.id}
                  className={`flex items-center justify-between rounded px-2 py-1 ${
                    cand.isActive
                      ? "bg-[var(--accent-subtle)] font-medium text-[var(--text-primary)]"
                      : "text-[var(--text-secondary)]"
                  }`}
                >
                  <div className="flex items-center gap-1.5">
                    {cand.isActive && <Check className="h-3.5 w-3.5 text-[var(--accent)]" />}
                    <span className="truncate">{cand.value}</span>
                    <span className="text-[10px] text-[var(--text-tertiary)] font-mono">({cand.sourceEngine})</span>
                  </div>
                  <span className="font-mono text-[11px] text-[var(--text-tertiary)]">
                    {Math.round(cand.confidence * 100)}%
                  </span>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}
