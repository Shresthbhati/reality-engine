"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  CircleDashed,
  Cpu,
  Loader2,
  Lightbulb,
  Plus,
} from "lucide-react";
import type {
  EvidenceStatus,
  QualityBar,
  QualityLevel,
  ReconstructionState,
  VersionRelation,
  WorldStatus,
} from "@/lib/api";
import {
  changeCategoryCounts,
  classifyReconstructionState,
  describeBuild,
  evidenceInVersion,
  modelStateCopy,
  versionEvidenceSummary,
  type RuntimeClassification,
} from "@/lib/api";
import type { WorldIR } from "@/types/worldir";
import ScaleCard from "@/components/reconstruct/ScaleCard";
import JobStages from "@/components/reconstruct/JobStages";
import ResourcePressurePanel from "@/components/reconstruct/ResourcePressurePanel";
import CameraCard from "@/components/reconstruct/CameraCard";
import ReadinessPanel from "@/components/reconstruct/ReadinessPanel";
import RoomSummaryCard from "@/components/reconstruct/RoomSummaryCard";
import { parseCaptureQuality } from "@/lib/viewport/structure-points-model";
import { cn } from "@/lib/utils";

const STATE_STYLE: Record<ReconstructionState, string> = {
  CAPTURING: "border-line-strong text-fg-muted",
  ANALYZING: "border-[var(--accent)]/50 text-[var(--accent)]",
  BUILDING_ROUGH_MODEL: "border-[var(--accent)]/50 text-[var(--accent)]",
  RECONSTRUCTING: "border-[var(--accent)]/50 text-[var(--accent)]",
  REFINING: "border-[var(--accent)]/50 text-[var(--accent)]",
  PARTIALLY_COMPLETE: "border-warning/60 text-warning",
  READY_TO_INSPECT: "border-success/60 text-success",
  NEEDS_MORE_EVIDENCE: "border-warning/60 text-warning",
  FAILED: "border-error/60 text-error",
  CANCELLED: "border-line-strong text-fg-muted",
};

const LEVEL_SEGMENTS: Record<QualityLevel, number> = { none: 0, low: 1, moderate: 2, good: 3, unknown: 0 };

const CONTRIBUTION_COPY: Record<string, string> = {
  first: "first view",
  new_view: "adds a new viewpoint",
  redundant: "mostly repeats an existing view",
  disconnected: "shares nothing verifiable with the rest",
  unknown: "not analysed",
};

const VERSION_RELATION_COPY: Record<VersionRelation, (label: string) => string> = {
  placed: (v) => `Part of ${v} and placed in it`,
  waiting: (v) => `Part of ${v} but not placed in it (kept, waiting for a photo that connects it)`,
  added_later: (v) => `Added after ${v}: not part of it`,
  unknown: (v) => `${v} did not record which photos it used`,
};


function QualityRow({ bar }: { bar: QualityBar }) {
  const filled = LEVEL_SEGMENTS[bar.level];
  const unknown = bar.level === "unknown";
  return (
    <div title={bar.basis} className="flex items-center gap-2 text-[11px]">
      <span className="w-28 shrink-0 text-fg-muted">{bar.name}</span>
      <div
        className="flex gap-0.5"
        role="img"
        aria-label={`${bar.name}: ${unknown ? "not measured" : bar.level}`}
      >
        {[0, 1, 2].map((i) => (
          <span
            key={i}
            className={cn(
              "h-2 w-6 rounded-sm",
              unknown ? "bg-elevated" : i < filled ? "bg-[var(--accent)]" : "bg-elevated",
            )}
          />
        ))}
      </div>
      <span className="text-fg-muted">{unknown ? "not measured" : bar.level}</span>
    </div>
  );
}

/** Plain-language failure line; a user-requested cancel is not an error. */
function failureCopy(status: WorldStatus, classification: RuntimeClassification): string {
  const f = status.failure;
  if (!f) return "";
  if (f.kind === "cancelled") return "Cancelled. Your photos are kept and the previous model is unchanged.";
  if (f.kind === "insufficient_evidence") return `Needs more evidence: ${f.message ?? "no usable photographs"}`;
  if (classification.category === "resource_refused" && classification.admission) {
    const parts: string[] = [];
    if (classification.admission.ram) {
      const { requiredMb, reserveMb, availableMb } = classification.admission.ram;
      parts.push(
        `RAM needs ${requiredMb} MB${reserveMb !== null ? ` + ${reserveMb} MB reserve` : ""}, ${availableMb} MB available`,
      );
    }
    if (classification.admission.vram) {
      const { requiredMb, freeMb, detail } = classification.admission.vram;
      parts.push(
        `VRAM needs ${requiredMb} MB, ${freeMb !== null ? `${freeMb} MB free` : (detail ?? "unavailable")}`,
      );
    }
    return parts.length > 0
      ? `Insufficient machine resources (${parts.join("; ")}).`
      : `Insufficient machine resources: ${f.message ?? "admission refused"}`;
  }
  return `Could not finish: ${f.message ?? "no details were recorded"}`;
}

/** Observed / Inferred / Unknown: how much of this model was seen, deduced, or is simply not known. */
function provenanceCounts(world: WorldIR | null | undefined) {
  const counts = { observed: 0, reconstructed: 0, inferred: 0, unknown: 0 };
  if (!world?.entities) return counts;
  for (const e of Object.values(world.entities)) {
    const p = String((e as { provenance?: string }).provenance ?? "UNKNOWN").toUpperCase();
    if (p === "OBSERVED") counts.observed += 1;
    else if (p === "RECONSTRUCTED") counts.reconstructed += 1;
    else if (p === "INFERRED" || p === "ESTIMATED") counts.inferred += 1;
    else counts.unknown += 1;
  }
  return counts;
}

type Physical = NonNullable<NonNullable<WorldStatus["model"]>["physical"]>;

/** How this version was built and why it was accepted: only what the engine reported, never a guess. */
function BuildSummary({ model, title }: { model: NonNullable<WorldStatus["model"]>; title: string }) {
  const b = describeBuild(model);
  const rows: [string, string | null][] = [
    ["Built by", b.method],
    ["Why", b.why],
    ["Frame", b.frame],
    ["Candidates", b.comparison],
    ["Decision", b.decision],
    ["Surface", b.dense],
  ];
  const shown = rows.filter(([, v]) => v);
  if (shown.length === 0) return null;
  return (
    <dl className="mt-2 space-y-0.5 text-[11px]" data-testid="how-built">
      <dt className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">{title}</dt>
      {shown.map(([k, v]) => (
        <dd key={k} data-testid={`how-built-${k.toLowerCase()}`} className="leading-relaxed text-fg-muted">
          <strong className="text-fg">{k}:</strong> {v}
        </dd>
      ))}
    </dl>
  );
}

/** What changed in the WORLD between versions (not how many entities the rebuild has). */
function PhysicalChanges({ physical }: { physical: Physical }) {
  const rows: [string, string[], string][] = [
    ["Added", physical.added ?? [], "text-success"],
    ["Extended", physical.extended ?? [], "text-success"],
    ["Refined", physical.refined ?? [], "text-info"],
    ["Represented differently", physical.represented_differently ?? [], "text-fg-muted"],
    ["Still uncertain", [...(physical.uncertain ?? []), ...(physical.not_reproduced ?? [])], "text-warning"],
  ];
  const open = physical.conflicts?.unresolved ?? 0;
  const touched = (physical.regions ?? []).filter((r) => r.status !== "unchanged" || (r.new_evidence_count ?? 0) > 0);
  return (
    <div className="space-y-0.5" data-testid="physical-changes">
      <ul className="flex flex-wrap gap-1" data-testid="change-counts" aria-label="Changes by kind">
        {changeCategoryCounts(physical.counts).map(({ kind, label, count }) => (
          <li
            key={kind}
            data-testid={`change-count-${kind}`}
            data-count={count}
            className={cn(
              "rounded border px-1.5 py-0 text-[10px]",
              count > 0 ? "border-[var(--border)] text-fg" : "border-[var(--border)] text-fg-subtle",
            )}
          >
            {label} {count}
          </li>
        ))}
      </ul>
      {physical.preserved ? (
        <p className="text-[11px] text-fg-muted">
          <strong className="text-fg">Preserved:</strong> {physical.preserved} surface
          {physical.preserved === 1 ? "" : "s"} unchanged
        </p>
      ) : null}
      {rows
        .filter(([, items]) => items.length > 0)
        .map(([label, items, color]) => (
          <p key={label} className={cn("text-[11px] leading-relaxed", color)}>
            <strong>{label}:</strong> {items.join("; ")}
          </p>
        ))}
      <p className={cn("text-[11px]", open ? "text-error" : "text-fg-muted")}>
        <strong>Conflicts:</strong> {open ? `${open} unresolved` : "none"}
      </p>
      {touched.length > 0 && (
        <ul className="mt-1 space-y-0.5">
          {touched.map((r) => (
            <li key={r.id} className="text-[10px] text-fg-muted">
              • {r.summary}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export interface ReconstructionStatusBarProps {
  status: WorldStatus | null;
  error: Error | null;
  world: WorldIR | null | undefined;
  /** version being inspected; null = current */
  selectedVersionId: string | null;
  onSelectVersion: (versionId: string | null) => void;
  onAddPhotos: () => void;
  onCompareVersions?: (base?: string, head?: string) => void;
  /** Stop the running reconstruction. Any version already adopted stands. */
  onCancel?: (jobId: string) => void;
  /** Re-run a failed/cancelled reconstruction (the photos are kept). */
  onRetry?: (sessionId: string) => void;
  /** Called after the user accepts/rejects a scale suggestion, so the owner can refresh `status`. */
  onScaleChanged?: () => void;
}

export default function ReconstructionStatusBar({
  status,
  error,
  world,
  selectedVersionId,
  onSelectVersion,
  onAddPhotos,
  onCompareVersions,
  onCancel,
  onRetry,
  onScaleChanged,
}: ReconstructionStatusBarProps) {
  const [showEvidence, setShowEvidence] = useState(false);
  const [showReadiness, setShowReadiness] = useState(false);
  const [visibleEvidenceCount, setVisibleEvidenceCount] = useState(50);
  // null = automatic: open while there is no model yet or when a failure needs attention,
  // collapsed to a one-line strip once a healthy model exists so the viewport keeps the space.
  const [expandedPref, setExpandedPref] = useState<boolean | null>(null);
  const counts = useMemo(() => provenanceCounts(world), [world]);
  // `/worlds/<id>?step=scale` (the reconstruct page's "Set scale" CTA) lands on the open scale card.
  const hasModel = Boolean(status?.has_model);
  useEffect(() => {
    if (!hasModel || new URLSearchParams(window.location.search).get("step") !== "scale") return;

    const t = setTimeout(() => {
      setExpandedPref(true);
      document.querySelector('[data-testid="scale-card"]')?.scrollIntoView({ block: "nearest" });
    }, 80);
    return () => clearTimeout(t);
  }, [hasModel]);

  // The workstation's primary action ("Set scale") asks this bar to open the scale card.
  useEffect(() => {
    const open = () => {
      setExpandedPref(true);
  
      setTimeout(() => document.querySelector('[data-testid="scale-card"]')?.scrollIntoView({ block: "nearest" }), 50);
    };
    window.addEventListener("reconstruction-expand", open);
    return () => window.removeEventListener("reconstruction-expand", open);
  }, []);

  if (!status) {
    return (
      <div className="flex h-10 items-center gap-2 px-3 text-xs text-fg-muted" role="status">
        {error ? (
          <>
            <AlertTriangle className="h-3.5 w-3.5 text-warning" aria-hidden />
            Reconstruction status unavailable: {error.message}
          </>
        ) : (
          <>
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> Reading reconstruction status…
          </>
        )}
      </div>
    );
  }

  const model = status.model;
  const copy = modelStateCopy(model?.model_state);
  const classification = classifyReconstructionState(status);
  const StateIcon = status.in_progress
    ? Loader2
    : status.state === "READY_TO_INSPECT"
      ? CheckCircle2
      : status.state === "FAILED" || status.state === "NEEDS_MORE_EVIDENCE"
        ? AlertTriangle
        : CircleDashed;
  const inspecting = selectedVersionId
    ? status.versions.find((v) => v.id === selectedVersionId) ?? null
    : status.versions.find((v) => v.is_current) ?? null;
  const viewingOld = Boolean(inspecting && !inspecting.is_current);
  // An older version explains itself from its own report, not the current version's.
  const own = viewingOld && inspecting ? inspecting : null;
  const prevLabel = own ? status.versions.find((v) => v.id === own.parent_version_id)?.label ?? null : null;
  const expanded = expandedPref ?? (!status.has_model || Boolean(status.failure));
  const topGuidance = status.guidance[0]?.message ?? null;

  return (
    <section aria-label="Reconstruction status" className="bg-[var(--bg-base)] text-fg">
      {/* results summary for the inspected version, read from its WorldIR */}
      {status.has_model && world && (
        <div className="border-b border-[var(--border)]">
          <RoomSummaryCard
            world={world}
            worldId={viewingOld ? null : status.world_id}
            refreshKey={model?.version_id}
            onPhotosAdded={onScaleChanged}
            scale={viewingOld ? null : model?.scale}
            imagesUsed={viewingOld ? inspecting?.images_used : model?.images_used}
            imagesRegistered={viewingOld ? inspecting?.registered_ids?.length ?? null : model?.images_registered}
            captureQuality={viewingOld ? null : parseCaptureQuality(model?.capture_quality)}
          />
        </div>
      )}
      {/* one-line strip: always visible */}
      <div className="flex h-9 items-center gap-2 px-3 text-[11px]">
        <span
          data-testid="reconstruction-state"
          className={cn(
            "inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-semibold tracking-wide",
            classification.category === "queued"
              ? STATE_STYLE.CAPTURING
              : STATE_STYLE[status.state],
          )}
        >
          <StateIcon className={cn("h-3.5 w-3.5", status.in_progress && "animate-spin")} aria-hidden />
          {classification.label}
        </span>
        {model && (
          <span className="shrink-0 text-fg-muted" data-testid="model-state">
            {copy.label} · {model.images_registered}/{model.images_used} photos placed
          </span>
        )}
        {model?.dense && (
          <span
            data-testid="dense-state"
            title={model.dense.detail}
            className={cn(
              "shrink-0 rounded border px-1.5 py-0 text-[10px] font-medium",
              model.dense.state === "dense"
                ? "border-success/40 text-success"
                : "border-[var(--border)] text-fg-muted",
            )}
          >
            {model.dense.state === "dense" ? "Dense" : "Sparse"}
          </span>
        )}
        {status.versions.length > 0 && (
          <span className="flex shrink-0 items-center gap-1" aria-label="Versions">
            {[...status.versions]
              .sort((a, b) => a.number - b.number)
              .map((v) => {
                const active = inspecting?.id === v.id;
                return (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => onSelectVersion(v.is_current ? null : v.id)}
                    aria-pressed={active}
                    data-testid={`version-${v.label}`}
                    title={`${v.images_used} photo${v.images_used === 1 ? "" : "s"}${v.is_current ? " · current" : ""}`}
                    className={cn(
                      "rounded border px-1.5 py-0 text-[10px] font-medium",
                      active
                        ? "border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--accent)]"
                        : "border-[var(--border)] text-fg-muted hover:bg-elevated",
                    )}
                  >
                    {v.label}
                  </button>
                );
              })}
          </span>
        )}
        <span className="min-w-0 flex-1 truncate text-fg-muted" title={topGuidance ?? undefined}>
          {viewingOld ? (
            <span className="text-warning">Viewing {inspecting?.label}, an earlier version</span>
          ) : status.failure ? (
            failureCopy(status, classification)
          ) : status.last_run?.unchanged ? (
            <span className="text-fg-muted">Already up to date: this model reflects all your photos</span>
          ) : status.last_run && !status.last_run.adopted ? (
            <span className="text-warning">Kept your current model: the new photos did not improve it yet</span>
          ) : (
            topGuidance ?? (status.in_progress ? "Working…" : "")
          )}
        </span>
        {status.in_progress && (
          <ResourcePressurePanel active={status.in_progress} compact className="hidden sm:inline-flex shrink-0" />
        )}
        {!status.in_progress && status.job && (status.state === "FAILED" || status.state === "CANCELLED") && (
          classification.category === "resource_refused" ? (
            <button
              type="button"
              onClick={() => setShowReadiness(true)}
              data-testid="recheck-readiness"
              className="shrink-0 rounded border border-warning/40 px-2 py-0 text-[10px] font-medium text-warning hover:bg-warning-subtle"
            >
              Check readiness
            </button>
          ) : onRetry ? (
            <button
              type="button"
              onClick={() => onRetry(status.job!.session_id)}
              data-testid="retry-reconstruction"
              className="shrink-0 rounded border border-[var(--accent)]/40 px-2 py-0 text-[10px] font-medium text-[var(--accent)] hover:bg-[var(--accent)]/10"
            >
              Try again
            </button>
          ) : null
        )}
        <button
          type="button"
          onClick={() => setShowReadiness((v) => !v)}
          aria-expanded={showReadiness}
          data-testid="toggle-readiness-panel"
          className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border)] px-1.5 py-0 text-[10px] text-fg-muted hover:bg-elevated hover:text-fg"
        >
          <Cpu className="h-3 w-3" aria-hidden />
          Readiness
        </button>
        {status.in_progress && status.job && onCancel && (
          <button
            type="button"
            onClick={() => onCancel(status.job!.id)}
            data-testid="cancel-reconstruction"
            className="shrink-0 rounded border border-error/40 px-2 py-0 text-[10px] font-medium text-error hover:bg-error-subtle"
          >
            Cancel
          </button>
        )}
        <button
          type="button"
          onClick={() => setExpandedPref(!expanded)}
          aria-expanded={expanded}
          className="inline-flex shrink-0 items-center gap-1 text-fg-muted hover:text-fg"
        >
          {expanded ? "Hide details" : "Details"}
          {expanded ? <ChevronDown className="h-3 w-3" /> : <ChevronUp className="h-3 w-3" />}
        </button>
      </div>

      {expanded && (
      <div className="max-h-[30vh] overflow-y-auto border-t border-[var(--border)]">
      <div className="flex flex-col gap-3 px-3 py-2.5 md:flex-row md:items-start md:gap-6">
        {/* state + model honesty */}
        <div className="min-w-0 md:w-[30%]">
          <div className="flex flex-wrap items-center gap-2">
            <span
              data-testid="reconstruction-state"
              className={cn(
                "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tracking-wide",
                classification.category === "queued"
                  ? STATE_STYLE.CAPTURING
                  : STATE_STYLE[status.state],
              )}
            >
              <StateIcon className={cn("h-3.5 w-3.5", status.in_progress && "animate-spin")} aria-hidden />
              {classification.label}
            </span>
            {model && (
              <span className="text-[11px] text-fg-muted" data-testid="model-state">
                Current spatial reconstruction · <strong className="text-fg">{copy.label}</strong>
              </span>
            )}
          </div>
          {status.job && (
            <div className="mt-1.5 space-y-2">
              <JobStages jobId={status.job.id} active={status.in_progress} />
              {(status.in_progress || status.state === "FAILED") && (
                <ResourcePressurePanel active={status.in_progress} admission={status.job.admission ?? null} />
              )}
            </div>
          )}
          {model ? (
            <>
              <p className="mt-1 text-[11px] leading-relaxed text-fg-muted">{copy.detail}</p>
              <p className="mt-1 text-[11px] text-fg-muted">
                {model.images_registered} of {model.images_used} photos placed in the model
                {model.scale?.state?.toLowerCase() === "relative" ? " · relative scale (no real-world units)" : ""}
              </p>
              {!viewingOld && <ScaleCard worldId={status.world_id} scale={model.scale} onChanged={onScaleChanged} />}
              {!viewingOld && <CameraCard worldId={status.world_id} onChanged={onScaleChanged} />}
              <p
                className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px]"
                title="Observed = seen directly. Inferred = deduced by the engine. Unknown = not seen, so not guessed."
              >
                <span className="text-success">Observed {counts.observed + counts.reconstructed}</span>
                <span className="text-warning">Inferred {counts.inferred}</span>
                <span className="text-fg-muted">Unknown {counts.unknown}</span>
              </p>
              <BuildSummary
                model={own?.strategy ? { ...model, strategy: own.strategy, verdict: own.verdict ?? null, dense: own.dense ?? undefined } : model}
                title={viewingOld ? `How ${own?.label ?? "this version"} was built` : "How this version was built"}
              />
            </>
          ) : (
            <p className="mt-1 text-[11px] text-fg-muted">
              {status.in_progress ? "The first model appears here as soon as it is ready." : "No model has been built yet."}
            </p>
          )}
          {own && (own.changes?.length ?? 0) > 0 ? (
            <div className="mt-2" data-testid="what-changed">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">
                What changed in {own.label}
                {prevLabel ? ` (versus ${prevLabel})` : ""}
              </h3>
              {own.change_counts && (
                <ul className="mt-1 flex flex-wrap gap-1" data-testid="change-counts" aria-label="Changes by kind">
                  {changeCategoryCounts(own.change_counts).map(({ kind, label, count }) => (
                    <li
                      key={kind}
                      data-testid={`change-count-${kind}`}
                      data-count={count}
                      className={cn(
                        "rounded border px-1.5 py-0 text-[10px]",
                        count > 0 ? "border-[var(--border)] text-fg" : "border-[var(--border)] text-fg-subtle",
                      )}
                    >
                      {label} {count}
                    </li>
                  ))}
                </ul>
              )}
              <ul className="mt-0.5 space-y-0.5">
                {own.changes!.map((c) => (
                  <li key={c} className="text-[11px] leading-relaxed text-fg-muted">
                    • {c}
                  </li>
                ))}
              </ul>
            </div>
          ) : viewingOld ? (
            <p className="mt-2 text-[11px] text-fg-subtle" data-testid="what-changed-unrecorded">
              {own?.parent_version_id ? "This version did not record what it changed." : "This is the first version: nothing to compare with."}
            </p>
          ) : null}
          {!viewingOld && model && (model.changes?.length ?? 0) > 0 && (
            <div className="mt-2" data-testid="what-changed">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">
                {viewingOld
                  ? `What changed in ${status.versions.find((v) => v.is_current)?.label ?? "the current version"} (the current version)`
                  : "What changed in this version"}
              </h3>
              {model.physical?.available && <PhysicalChanges physical={model.physical} />}
              <details className="mt-1" open={!model.physical?.available}>
                <summary className="cursor-pointer text-[10px] text-fg-subtle">
                  {model.physical?.available ? "Counts and details" : "Details"}
                </summary>
              <ul className="mt-0.5 space-y-0.5">
                {model.changes!.map((c) => (
                  <li key={c} className="text-[11px] leading-relaxed text-fg-muted">
                    • {c}
                  </li>
                ))}
                {(model.uncertainties ?? []).map((u) => (
                  <li key={u} className="text-[11px] leading-relaxed text-warning">
                    • Still uncertain: {u}
                  </li>
                ))}
              </ul>
              </details>
            </div>
          )}
          {model && (model.conflicts ?? []).some((c) => c.status === "unresolved") && (
            <div className="mt-2" data-testid="conflicting-evidence">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-error">Conflicting evidence</h3>
              <ul className="mt-0.5 space-y-0.5">
                {model.conflicts!
                  .filter((c) => c.status === "unresolved")
                  .map((c) => (
                    <li key={c.id} className="text-[11px] leading-relaxed text-fg-muted" title={c.summary}>
                      • Two estimates for where one photo was taken disagree ({c.hypotheses.length} kept). More
                      evidence can settle it.
                    </li>
                  ))}
              </ul>
            </div>
          )}
          {status.last_run && !status.last_run.adopted && (
            <div
              role="status"
              data-testid="candidate-not-adopted"
              className="mt-2 rounded border border-warning/40 bg-warning-subtle px-2 py-1.5 text-[11px] text-warning"
            >
              Your new photos are stored, but rebuilding with them did not improve this model, so the current
              version is kept. They will be tried again as more evidence arrives.
              <ul className="mt-1 space-y-0.5 text-warning/90">
                {status.last_run.reasons.map((r) => (
                  <li key={r}>• {r}</li>
                ))}
              </ul>
            </div>
          )}
          {status.failure && (
            <div
              role="alert"
              className="mt-2 rounded border border-error/40 bg-error-subtle px-2 py-1.5 text-[11px] text-error space-y-1.5"
            >
              <div>
                {failureCopy(status, classification)}
                {status.has_model ? " The previous model is still shown." : ""}
              </div>
              {classification.admission && (
                <div
                  data-testid="admission-breakdown"
                  className="rounded border border-error/30 bg-[var(--bg-base)] px-2 py-1.5 text-[10px] text-fg space-y-1"
                >
                  {classification.admission.ram && (
                    <div>
                      <strong>RAM:</strong> Required {classification.admission.ram.requiredMb} MB
                      {classification.admission.ram.reserveMb !== null
                        ? ` (+ ${classification.admission.ram.reserveMb} MB reserve)`
                        : ""}{" "}
                      · Available {classification.admission.ram.availableMb} MB
                    </div>
                  )}
                  {classification.admission.vram && (
                    <div>
                      <strong>VRAM:</strong> Required {classification.admission.vram.requiredMb} MB ·{" "}
                      {classification.admission.vram.freeMb !== null
                        ? `Free ${classification.admission.vram.freeMb} MB`
                        : (classification.admission.vram.detail ?? "reading unavailable")}
                    </div>
                  )}
                  {classification.admission.waitedSeconds !== null && (
                    <div className="text-fg-muted">
                      Waited {classification.admission.waitedSeconds}s for memory to clear before refusing.
                    </div>
                  )}
                  <div className="text-fg-muted">
                    Free system memory or close other heavy processes, then recheck machine readiness before starting a new run.
                  </div>
                </div>
              )}
              {status.failure.message && (
                <p
                  data-testid="failure-raw-diagnostic"
                  className="rounded border border-[var(--border)] bg-[var(--bg-base)] px-2 py-1 font-mono text-[10px] text-fg-muted break-words"
                >
                  {status.failure.message}
                </p>
              )}
              <div className="flex flex-wrap items-center gap-2">
                {classification.category === "resource_refused" ? (
                  <button
                    type="button"
                    onClick={() => setShowReadiness(true)}
                    data-testid="open-readiness-panel"
                    className="rounded border border-warning/40 bg-[var(--bg-base)] px-2 py-0.5 text-[10px] font-medium text-warning hover:bg-elevated cursor-pointer"
                  >
                    Recheck machine readiness
                  </button>
                ) : (
                  !status.in_progress && status.job && onRetry && (status.state === "FAILED" || status.state === "CANCELLED") && (
                    <button
                      type="button"
                      onClick={() => onRetry(status.job!.session_id)}
                      className="rounded border border-error/40 bg-[var(--bg-base)] px-2 py-0.5 text-[10px] font-medium text-error hover:bg-elevated cursor-pointer"
                    >
                      Try again
                    </button>
                  )
                )}
                {status.state === "NEEDS_MORE_EVIDENCE" && (
                  <button
                    type="button"
                    onClick={onAddPhotos}
                    className="rounded border border-warning/40 bg-[var(--bg-base)] px-2 py-0.5 text-[10px] font-medium text-warning hover:bg-elevated cursor-pointer"
                  >
                    Add evidence
                  </button>
                )}
                {(/colmap|engine|unavailable|tool|admission|memory|ram|vram/i.test(status.failure.message ?? "")) && (
                  <Link href="/settings" className="text-[10px] underline text-fg hover:text-[var(--accent)]">
                    Check Reconstruction Tools
                  </Link>
                )}
              </div>
            </div>
          )}
        </div>

        {/* evidence quality */}
        <div className="min-w-0 md:w-[28%]">
          <div className="mb-1 flex items-center justify-between">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">Evidence</h3>
            <button
              type="button"
              onClick={() => setShowEvidence((v) => !v)}
              className="inline-flex items-center gap-1 text-[11px] text-fg-muted hover:text-fg"
              aria-expanded={showEvidence}
            >
              {status.evidence_summary.count} image{status.evidence_summary.count === 1 ? "" : "s"}
              {showEvidence ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
            </button>
          </div>
          {status.evidence_summary.headline && (
            <p className="mb-1.5 text-[11px] text-fg-muted">{status.evidence_summary.headline}</p>
          )}
          <div className="space-y-1">
            {status.evidence_summary.quality.map((q) => (
              <QualityRow key={q.name} bar={q} />
            ))}
            {status.evidence_summary.quality.length === 0 && (
              <p className="text-[11px] text-fg-subtle">Quality is measured once the photos are analysed.</p>
            )}
          </div>
        </div>

        {/* guidance */}
        <div className="min-w-0 flex-1">
          <div className="mb-1 flex items-center justify-between gap-2">
            <h3 className="inline-flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-fg-muted">
              <Lightbulb className="h-3 w-3 text-warning" aria-hidden /> What would help most
            </h3>
            <button
              type="button"
              onClick={onAddPhotos}
              className="inline-flex items-center gap-1 rounded border border-[var(--accent)]/40 bg-[var(--accent)]/10 px-2 py-0.5 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)]/20"
            >
              <Plus className="h-3 w-3" aria-hidden /> Add evidence
            </button>
            {world?.id && (
              <Link href={`/capture?world=${encodeURIComponent(world.id)}`} className="text-[11px] text-[var(--accent)] underline">
                Capture tips
              </Link>
            )}
          </div>
          <ul className="space-y-1" data-testid="guidance">
            {status.guidance.slice(0, 4).map((g, i) => (
              <li key={`${g.kind}-${i}`} title={`Based on: ${g.basis}`} className="text-[11px] leading-relaxed text-fg-muted">
                • {g.message}
              </li>
            ))}
            {status.guidance.length === 0 && (
              <li className="text-[11px] text-fg-subtle">
                {status.in_progress ? "Suggestions appear when the model is ready." : "No suggestions yet."}
              </li>
            )}
          </ul>
        </div>
      </div>

      {/* versions */}
      {status.versions.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 border-t border-[var(--border)] px-3 py-1.5">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">Versions</span>
          {[...status.versions]
            .sort((a, b) => a.number - b.number)
            .map((v) => {
              const active = inspecting?.id === v.id;
              return (
                <button
                  key={v.id}
                  type="button"
                  onClick={() => onSelectVersion(v.is_current ? null : v.id)}
                  aria-pressed={active}
                  title={`${v.images_used} photo${v.images_used === 1 ? "" : "s"} · ${
                    v.model_state ? modelStateCopy(v.model_state).label.toLowerCase() : "state not recorded"
                  }${v.is_current ? " · current" : ""}`}
                  className={cn(
                    "rounded-md border px-2 py-0.5 text-[11px] font-medium",
                    active
                      ? "border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--accent)]"
                      : "border-[var(--border)] text-fg-muted hover:bg-elevated",
                  )}
                >
                  {v.label}
                  <span className="ml-1 text-[10px] text-fg-subtle">{v.images_used} photos</span>
                </button>
              );
            })}
          {status.versions.length > 1 && onCompareVersions && inspecting && (
            <button
              type="button"
              onClick={() => onCompareVersions(inspecting.parent_version_id ?? undefined, inspecting.id)}
              className="text-[11px] text-fg-muted underline-offset-2 hover:text-fg hover:underline"
            >
              What changed in {inspecting.label}?
            </button>
          )}
          {viewingOld && (
            <span className="text-[11px] text-warning" role="status">
              Viewing an earlier version ({inspecting?.label}).{" "}
              <button type="button" className="underline" onClick={() => onSelectVersion(null)}>
                Back to current
              </button>
            </span>
          )}
        </div>
      )}

      {showEvidence && (
        <>
        {viewingOld && inspecting && (
          <p className="border-t border-[var(--border)] px-3 py-1 text-[11px] text-warning" data-testid="evidence-version-summary">
            {versionEvidenceSummary(status.evidence, inspecting)}
          </p>
        )}
        <ul className="max-h-40 divide-y divide-[var(--border)] overflow-y-auto border-t border-[var(--border)] text-[11px]">
          {status.evidence.slice(0, visibleEvidenceCount).map((e: EvidenceStatus) => (
            <li key={e.id} className="flex items-center gap-3 px-3 py-1">
              <span className="w-48 shrink-0 truncate text-fg" title={e.name}>
                {e.name}
              </span>
              <span className="w-32 shrink-0 text-fg-muted" title={e.class_basis ?? undefined}>
                {e.evidence_class ?? "not analysed"}
                {e.used_for_geometry === false ? " · context only" : ""}
              </span>
              {viewingOld && inspecting ? (
                <span className="text-fg-muted" data-testid={`evidence-in-${inspecting.label}`}>
                  {VERSION_RELATION_COPY[evidenceInVersion(e.id, inspecting)](inspecting.label)}
                </span>
              ) : (
              <span className="text-fg-muted">
                {e.contribution ? CONTRIBUTION_COPY[e.contribution] ?? e.contribution : "waiting for analysis"}
                {e.registration?.state === "waiting"
                  ? ` · waiting for a photo that connects it (tried ${e.registration.attempts}×, kept)`
                  : e.registered === false
                    ? " · not placed in the model"
                    : ""}
              </span>
              )}
            </li>
          ))}
        </ul>
        {status.evidence.length > visibleEvidenceCount && (
          <div className="border-t border-[var(--border)] px-3 py-1 text-center">
            <button
              type="button"
              data-testid="show-more-evidence"
              onClick={() => setVisibleEvidenceCount((c) => c + 50)}
              className="text-[11px] text-[var(--accent)] hover:underline cursor-pointer"
            >
              Show {Math.min(50, status.evidence.length - visibleEvidenceCount)} more ({status.evidence.length - visibleEvidenceCount} remaining)
            </button>
          </div>
        )}
        </>
      )}
      </div>
      )}
      {showReadiness && (
        <div className="max-h-[45vh] overflow-y-auto border-t border-[var(--border)] p-3">
          <ReadinessPanel
            admission={classification.admission}
            onClose={() => setShowReadiness(false)}
          />
        </div>
      )}
    </section>
  );
}
