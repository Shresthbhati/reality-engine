"use client";

import React, { useEffect, useState } from "react";
import { Activity, Camera, Layers, ShieldAlert, X, Box } from "lucide-react";
import type { WorldStatus } from "@/lib/api/reconstructions";
import { fetchJobStages, type JobStage } from "@/lib/api/job-stages";
import type { CamerasPayload, WorldIR } from "@/types/worldir";
import type { MeshLike } from "@/lib/viewport/geometry-integrity";
import {
  buildReconstructionQualityReport,
  type MetricProvenance,
  type QualityMetricRow,
} from "@/lib/studio/quality-dashboard-model";
import { extractUncertainEntities } from "@/lib/studio/uncertainty-explorer-model";

interface ReconstructionQualityModalProps {
  isOpen: boolean;
  onClose: () => void;
  status: WorldStatus | null;
  world: WorldIR | null;
  points: Float32Array | null;
  mesh: MeshLike | null;
  cameras: CamerasPayload | null;
  onSelectEntity?: (id: string) => void;
}

const PROV_LABEL: Record<MetricProvenance, { text: string; cls: string }> = {
  measured: { text: "Measured", cls: "text-[var(--success)] border-[var(--success)]/30 bg-[var(--success-subtle)]" },
  estimated: { text: "Estimated", cls: "text-[var(--warning)] border-[var(--warning)]/30 bg-[var(--warning-subtle)]" },
  model_predicted: { text: "Model", cls: "text-[var(--accent)] border-[var(--accent)]/30 bg-[var(--accent-subtle)]" },
  unverified: { text: "Unverified", cls: "text-[var(--warning)] border-[var(--warning)]/30 bg-[var(--warning-subtle)]" },
  not_available: { text: "Unavailable", cls: "text-[var(--text-tertiary)] border-[var(--border)] bg-[var(--bg-base)]" },
};

function MetricSection({
  title,
  icon: Icon,
  rows,
}: {
  title: string;
  icon: React.ComponentType<{ className?: string }>;
  rows: QualityMetricRow[];
}) {
  return (
    <section className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-3.5 space-y-2.5">
      <h4 className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
        <Icon className="h-3.5 w-3.5 text-[var(--accent)]" />
        <span>{title}</span>
      </h4>
      <div className="divide-y divide-[var(--border-subtle)] text-xs">
        {rows.map((r) => {
          const p = PROV_LABEL[r.provenance];
          return (
            <div key={r.id} className="flex items-center justify-between gap-2 py-1.5" title={r.detail}>
              <span className="text-[var(--text-secondary)]">{r.label}</span>
              <div className="flex items-center gap-2">
                <span className="font-mono text-[var(--text-primary)]">{r.value}</span>
                <span className={`rounded border px-1.5 py-0.5 text-[9px] uppercase tracking-wide ${p.cls}`}>
                  {p.text}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default function ReconstructionQualityModal({
  isOpen,
  onClose,
  status,
  world,
  points,
  mesh,
  cameras,
  onSelectEntity,
}: ReconstructionQualityModalProps) {
  const [stages, setStages] = useState<JobStage[] | null>(null);
  const jobId = status?.job?.id ?? null;

  useEffect(() => {
    if (!isOpen || !jobId) return;
    let cancelled = false;
    fetchJobStages(jobId)
      .then((s) => {
        if (!cancelled) setStages(s);
      })
      .catch(() => {
        if (!cancelled) setStages(null);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen, jobId]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const report = buildReconstructionQualityReport({ status, world, points, mesh, cameras, stages });

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Reconstruction Quality and Uncertainty"
      data-testid="quality-dashboard-modal"
    >
      <div
        className="flex max-h-[85vh] w-full max-w-4xl flex-col overflow-hidden rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-[var(--border)] px-5">
          <div>
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Reconstruction Quality &amp; Uncertainty
            </h3>
            <p className="text-[11px] text-[var(--text-tertiary)]">
              Separate measured, estimated, and unavailable metrics — no fabricated composite score.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close quality dashboard"
            className="rounded p-1.5 text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {/* Confidence & Provenance Summary */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
            {([
              ["Measured", report.confidence.measured, "text-[var(--success)]"],
              ["Reconstructed", report.confidence.reconstructed, "text-[var(--accent)]"],
              ["Estimated", report.confidence.estimated, "text-[var(--warning)]"],
              ["Unverified / Unknown", report.confidence.unknown, "text-[var(--text-muted)]"],
              ["Low Confidence (<50%)", report.confidence.lowConfidenceCount, "text-[var(--error)]"],
            ] as const).map(([label, count, cls]) => (
              <div key={label} className="rounded-md border border-[var(--border)] bg-[var(--bg-elevated)] p-2.5">
                <span className="block text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">{label}</span>
                <span className={`mt-0.5 block font-mono text-base font-bold ${cls}`}>{count}</span>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <MetricSection title="Camera quality" icon={Camera} rows={report.camera} />
            <MetricSection title="Geometry quality" icon={Box} rows={report.geometry} />
            <MetricSection title="Spatial quality" icon={Layers} rows={report.spatial} />
            <MetricSection title="Processing quality" icon={Activity} rows={report.processing} />
          </div>

          {status?.model?.uncertainties && status.model.uncertainties.length > 0 && (
            <div className="rounded-lg border border-[var(--warning)]/40 bg-[var(--warning-subtle)] p-3 text-xs space-y-1">
              <div className="flex items-center gap-1.5 font-semibold text-[var(--warning)]">
                <ShieldAlert className="h-3.5 w-3.5" />
                <span>Recorded model uncertainties</span>
              </div>
              <ul className="list-disc pl-5 text-[11px] text-[var(--text-primary)] space-y-0.5">
                {status.model.uncertainties.map((u) => (
                  <li key={u}>{u}</li>
                ))}
              </ul>
            </div>
          )}

          {(() => {
            const uncertain = extractUncertainEntities(world);
            if (uncertain.length === 0) return null;
            return (
              <section className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-3.5 space-y-2" data-testid="uncertainty-explorer-list">
                <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                  Uncertain &amp; Incomplete Entities ({uncertain.length})
                </h4>
                <div className="max-h-48 divide-y divide-[var(--border-subtle)] overflow-y-auto text-xs">
                  {uncertain.map((item) => (
                    <div key={item.id} className="flex items-center justify-between gap-2 py-1.5">
                      <div className="min-w-0">
                        <span className="font-medium text-[var(--text-primary)]">{item.label}</span>{" "}
                        <span className="font-mono text-[10px] text-[var(--text-tertiary)]">({item.type})</span>
                        <p className="text-[11px] text-[var(--warning)]">{item.reasons.join(" · ")}</p>
                      </div>
                      {onSelectEntity && (
                        <button
                          type="button"
                          onClick={() => {
                            onSelectEntity(item.id);
                            onClose();
                          }}
                          className="shrink-0 rounded border border-[var(--accent)]/40 px-2 py-0.5 text-[10px] font-medium text-[var(--accent)] hover:bg-[var(--accent)]/10 cursor-pointer"
                        >
                          Inspect
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </section>
            );
          })()}
        </div>
      </div>
    </div>
  );
}
