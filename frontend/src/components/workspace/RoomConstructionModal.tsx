"use client";

import { useState } from "react";
import {
  Workflow,
  X,
  Play,
  CheckCircle2,
  AlertCircle,
  Cpu,
  Layers,
  Box,
  Compass,
  Camera,
  Loader2,
} from "lucide-react";

import { jobOutcome } from "@/lib/api/job-status";

/** A session attached to this world, as offered in the selector. */
export interface ConstructionSessionOption {
  id: string;
  name: string;
}

interface RoomConstructionModalProps {
  worldId: string;
  /** Sessions attached to this world; the job is enqueued for the selected one. */
  sessions: ConstructionSessionOption[];
  /** Currently selected session; null when the world has none attached. */
  sessionId: string | null;
  onSelectSession?: (sessionId: string | null) => void;
  isOpen: boolean;
  onClose: () => void;
  onReconstructionSuccess?: () => void;
}

const POLL_INTERVAL_MS = 2000;
const MAX_POLLS = 60; // ~2 minutes; the backend job is the source of truth

/**
 * The only terminal outcomes a reconstruction job can report
 * (apps/api/jobs.py: `job.status` becomes JOB_SUCCEEDED / JOB_PARTIAL after
 * grading, and a version row is adopted on exactly those paths). There is no
 * "completed" status -- treating one as success was how this modal could
 * announce "WorldIR compiled and persisted to WorldStore" for a run that
 * never committed anything.
 */
interface ReconstructionOutcome {
  status: "succeeded" | "partial";
  versionId: string;
  degraded: string[];
}

/**
 * Backend job stages (apps/api/jobs.py `job.stage`) mapped onto the modal's
 * progress steps. An unmapped stage is not a failure — the run continues and
 * simply shows no step highlight.
 */
const STAGE_TO_STEP: Record<string, number> = {
  checking_reconstruction_backend: 1,
  resolving_evidence: 1,
  evidence: 1,
  reconstructing: 2,
  sfm: 2,
  scale: 3,
  depth: 4,
  planes: 5,
  compiling: 6,
  worldir: 6,
  committing_version: 7,
  worldstore: 7,
};

function stepForStage(stage: string | null | undefined): number | null {
  if (!stage) return null;
  return STAGE_TO_STEP[stage] ?? null;
}

export type ReconstructionJobStatus =
  | "idle"
  | "queued"
  | "running"
  | "partial"
  | "succeeded"
  | "failed"
  | "needs_more_evidence"
  | "cancelled"
  | "unknown";

export default function RoomConstructionModal({
  worldId,
  sessions,
  sessionId,
  onSelectSession,
  isOpen,
  onClose,
  onReconstructionSuccess,
}: RoomConstructionModalProps) {
  const [running, setRunning] = useState(false);
  const [jobStatus, setJobStatus] = useState<ReconstructionJobStatus>("idle");
  const [activeStage, setActiveStage] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<ReconstructionOutcome | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState(false);

  if (!isOpen) return null;

  const STAGES = [
    {
      id: 1,
      title: "Evidence Ingestion & Validation",
      desc: "Parse camera telemetry, verify image integrity, check timestamp synchronization.",
      icon: Camera,
    },
    {
      id: 2,
      title: "SfM Multi-View Pose Estimation",
      desc: "Extract features, pair-wise matching, solve camera intrinsics & extrinsics.",
      icon: Compass,
    },
    {
      id: 3,
      title: "Metric Scale Calibration",
      desc: "Calibrate Euclidean metric scale against sensor baseline references.",
      icon: Layers,
    },
    {
      id: 4,
      title: "Monocular Depth Alignment & Fusion",
      desc: "Metricize monocular depth predictions using SfM sparse point cloud anchors.",
      icon: Cpu,
    },
    {
      id: 5,
      title: "Structural Plane Promotion",
      desc: "Extract planar primitives (floor, ceiling, bounding walls) from 3D points.",
      icon: Box,
    },
    {
      id: 6,
      title: "WorldIR Canonical Compilation",
      desc: "Compile entities, bounding boxes, level-of-detail meshes into intermediate representation.",
      icon: Workflow,
    },
    {
      id: 7,
      title: "WorldStore Version Snapshot",
      desc: "Commit immutable version lineage to WorldStore ledger with provenance audit.",
      icon: CheckCircle2,
    },
  ];

  const handleRunPipeline = async () => {
    if (!sessionId) {
      setError(
        "This world has no attached capture session to reconstruct. Attach a session with evidence first."
      );
      return;
    }

    setRunning(true);
    setJobStatus("queued");
    setError(null);
    setOutcome(null);
    setActiveStage(1);

    try {
      // Enqueue a real RECONSTRUCT_SESSION job for this session. The 200 is
      // an enqueue acknowledgement, not a result — the job id is polled below.
      const res = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}/reconstruct`,
        { method: "POST" }
      );

      const data = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(
          data?.detail ??
            data?.error ??
            `Reconstruction could not be enqueued (HTTP ${res.status}).`
        );
      }

      const jobId = data?.job_id;
      if (!jobId) {
        throw new Error("API accepted the request but returned no job id to track.");
      }
      setActiveJobId(jobId);

      let pollCount = 0;
      let lastStage: string | null = null;
      while (pollCount < MAX_POLLS) {
        await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
        const jobRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);

        if (!jobRes.ok) {
          // 401/403/404 will not heal by waiting: the job cannot be observed, so say so instead of polling for two
          // minutes and then claiming it "may still finish". Other failures (5xx, timeouts) are transient: keep
          // polling until the budget is spent, then report honestly.
          if (jobRes.status === 401 || jobRes.status === 403 || jobRes.status === 404) {
            setRunning(false);
            setActiveStage(null);
            setJobStatus("failed");
            setError(`Job ${jobId} cannot be read (HTTP ${jobRes.status}); its outcome is unknown.`);
            return;
          }
          pollCount++;
          continue;
        }

        const job = await jobRes.json();

        // A status this client does not know is neither progress nor success: stop and say so.
        // It is displayed as "unknown" -- never mapped to success, in-progress, or failure.
        if (jobOutcome(job) === "unrecognised") {
          setRunning(false);
          setActiveStage(null);
          setJobStatus("unknown");
          setError(`Job ${jobId} reported an unrecognised status (${String(job?.status)}); its outcome cannot be shown.`);
          return;
        }

        // Not enough usable evidence is a different outcome from a crash: the fix is more photos, not a retry.
        if (jobOutcome(job) === "needs_more_evidence") {
          setRunning(false);
          setActiveStage(null);
          setJobStatus("needs_more_evidence");
          setError(job.error || "The photo set does not contain enough usable evidence. Add more overlapping photos.");
          return;
        }

        if (job.status === "running" || job.status === "queued") {
          setJobStatus(job.status);
        }

        if (job.stage && job.stage !== lastStage) {
          lastStage = job.stage;
          const step = stepForStage(job.stage);
          if (step) setActiveStage(step);
        }

        // Real terminal statuses only. "succeeded" and "partial" are the two
        // outcomes on which the worker adopts a WorldStore version, and the
        // job payload carries that version id -- without it there is no
        // result to report, whatever the status string says.
        if (job.status === "succeeded" || job.status === "partial") {
          const payload = (job.payload ?? {}) as {
            version_id?: unknown;
            degraded?: unknown;
          };
          const versionId = typeof payload.version_id === "string" ? payload.version_id : null;
          const degraded = Array.isArray(payload.degraded)
            ? payload.degraded.filter((r): r is string => typeof r === "string")
            : [];

          if (!versionId) {
            setRunning(false);
            setJobStatus("failed");
            setActiveStage(null);
            setError(
              `Job ${jobId} reported '${job.status}' but carries no committed WorldStore ` +
                "version id. Nothing was adopted for this world — re-run reconstruction " +
                "and check the API logs."
            );
            return;
          }

          setActiveStage(7);
          setJobStatus(job.status);
          setOutcome({ status: job.status, versionId, degraded });
          setRunning(false);
          onReconstructionSuccess?.();
          return;
        }

        if (job.status === "failed") {
          setJobStatus("failed");
          throw new Error(job.error || "Reconstruction job failed during processing.");
        }

        if (job.status === "cancelled") {
          // Returns directly (like succeeded/partial above) instead of
          // throwing into the catch block below, which unconditionally
          // stamps jobStatus "failed" -- that clobbered the correct
          // "cancelled" status just set on the line above, so a job the
          // operator explicitly cancelled was reported to the user as a
          // failure.
          setJobStatus("cancelled");
          setRunning(false);
          setActiveStage(null);
          setError("Reconstruction was cancelled.");
          return;
        }

        pollCount++;
      }

      // Budget exhausted: the job is still running server-side. Say so instead
      // of reporting a success that was never observed.
      setRunning(false);
      setActiveStage(null);
      setError(
        `Job ${jobId} was still ${lastStage ?? "queued"} after ` +
          `${Math.round((MAX_POLLS * POLL_INTERVAL_MS) / 1000)}s of polling. ` +
          "The reconstruction may still finish server-side; re-open the world to see its version."
      );
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      setError(message || "Reconstruction failed for an unknown reason.");
      setRunning(false);
      setJobStatus("failed");
      setActiveStage(null);
    }
  };

  const handleCancel = async () => {
    if (!activeJobId) return;
    setCancelling(true);
    try {
      // POST /api/jobs/{id}/cancel (apps/api/routes_jobs.py): 200 for an
      // already-terminal/queued job, 202 while a running job winds down,
      // 409 if some OTHER terminal state raced ahead of this request. The
      // poll loop above is what actually observes job.status === "cancelled"
      // and updates the UI -- this call only requests it.
      const res = await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, {
        method: "POST",
      });
      if (!res.ok && res.status !== 409) {
        const data = await res.json().catch(() => null);
        throw new Error(data?.detail ?? data?.error ?? `Cancel request failed (HTTP ${res.status}).`);
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      setError(`Cancel request failed: ${message}`);
    } finally {
      setCancelling(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[var(--bg-base)]/80 backdrop-blur-sm select-none"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl max-h-[90vh] rounded-lg flex flex-col overflow-hidden bg-[var(--bg-surface)] border border-[var(--border)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 h-14 border-b border-[var(--border)] bg-[var(--bg-surface)]">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-md flex items-center justify-center bg-[var(--accent)]/10 text-[var(--accent)] border border-[var(--accent)]/20">
              <Workflow className="w-4 h-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">Room Construction Pipeline</h3>
                {jobStatus !== "idle" && (
                  <span
                    className={`text-[9px] font-mono font-bold uppercase px-2 py-0.5 rounded border ${
                      jobStatus === "succeeded"
                        ? "bg-[var(--success)]/20 text-[var(--success)] border-[var(--success)]/40"
                        : jobStatus === "partial"
                        ? "bg-[var(--warning)]/20 text-[var(--warning)] border-[var(--warning)]/40"
                        : jobStatus === "running"
                        ? "bg-[var(--accent)]/20 text-[var(--accent)] border-[var(--accent)]/40 animate-pulse"
                        : jobStatus === "queued"
                        ? "bg-[var(--warning-subtle)] text-[var(--warning)] border-[var(--warning)]"
                        : jobStatus === "failed"
                        ? "bg-[var(--error-subtle)] text-[var(--error)] border-[var(--error)]"
                        : jobStatus === "unknown"
                        ? "bg-[var(--bg-elevated)] text-[var(--text-tertiary)] border-[var(--border)]"
                        : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border-[var(--border)]"
                    }`}
                  >
                    {jobStatus}
                  </span>
                )}
              </div>
              <p className="text-[11px] font-mono text-[var(--text-secondary)]">
                Spatial World: <span className="text-[var(--accent)]">{worldId}</span>
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close room construction dialog"
            onClick={onClose}
            className="p-1.5 rounded-md text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Content Body */}
        <div className="flex-1 min-h-0 overflow-y-auto p-5 space-y-5 text-xs">
          {/* Evidence source. The reconstruction job is per-Session, so this
              is the only input that actually changes what runs. */}
          <div className="p-3 rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)]">
            <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider block mb-1">
              Capture Session
            </label>
            <select
              aria-label="Capture Session"
              value={sessionId ?? ""}
              onChange={(e) => onSelectSession?.(e.target.value || null)}
              disabled={running || sessions.length === 0}
              className="w-full h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
            >
              {sessions.length === 0 && (
                <option value="">No sessions attached to this world</option>
              )}
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name || s.id}
                </option>
              ))}
            </select>
            <p className="text-[10px] text-[var(--text-tertiary)] mt-1.5 leading-relaxed">
              Reconstruction runs on this session&apos;s stored evidence using the
              backend&apos;s own pipeline configuration (SfM backend, depth model,
              acceleration).
            </p>
          </div>

          {/* Canonical 7 Pipeline Stages */}
          <div className="space-y-2">
            <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
              Canonical Pipeline Stages
            </h4>
            <div className="space-y-1.5">
              {STAGES.map((s) => {
                const Icon = s.icon;
                const isActive = activeStage === s.id;
                const isPast = activeStage !== null && activeStage > s.id;
                // Stages are only all-complete when the run actually
                // succeeded; a partial run keeps its unreached stages
                // showing as pending instead of claiming the pipeline
                // finished.
                const isFinished = outcome?.status === "succeeded";
                const isDone = isPast || isFinished;

                return (
                  <div
                    key={s.id}
                    className={`p-2.5 rounded-lg border transition-colors flex items-start gap-3 ${
                      isActive
                        ? "bg-[var(--bg-elevated)] border-[var(--accent)]"
                        : isDone
                        ? "bg-[var(--bg-elevated)] border-[var(--success)]/40"
                        : "bg-[var(--bg-elevated)] border-[var(--border)]"
                    }`}
                  >
                    <div
                      className={`p-1.5 rounded shrink-0 mt-0.5 ${
                        isActive
                          ? "bg-[var(--accent)]/20 text-[var(--accent)]"
                          : isDone
                          ? "bg-[var(--success)]/20 text-[var(--success)]"
                          : "bg-[var(--bg-elevated)] text-[var(--text-secondary)]"
                      }`}
                    >
                      {isActive ? (
                        <Loader2 className="w-4 h-4 animate-spin text-[var(--accent)]" />
                      ) : isDone ? (
                        <CheckCircle2 className="w-4 h-4 text-[var(--success)]" />
                      ) : (
                        <Icon className="w-4 h-4" />
                      )}
                    </div>

                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-[var(--text-primary)]">{s.title}</span>
                        <span
                          className={`text-[10px] font-mono px-1.5 py-0.2 rounded ${
                            isActive
                              ? "bg-[var(--accent)]/20 text-[var(--accent)]"
                              : isPast || isFinished
                              ? "bg-[var(--success)]/20 text-[var(--success)]"
                              : "bg-[var(--bg-elevated)] text-[var(--text-tertiary)]"
                          }`}
                        >
                          {isActive
                            ? "RUNNING"
                            : isDone
                            ? "COMPLETE"
                            : "PENDING"}
                        </span>
                      </div>
                      <p className="text-[11px] text-[var(--text-secondary)] mt-0.5">{s.desc}</p>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Honest Error Status */}
          {error && (
            <div className="p-3 rounded-lg border border-[var(--error)]/50 bg-[var(--error-subtle)] text-[var(--error)] flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <div className="font-semibold text-xs">Reconstruction did not complete</div>
                <div className="text-[11px] leading-relaxed text-[var(--text-secondary)] font-mono">
                  {error}
                </div>
              </div>
            </div>
          )}

          {/* Outcome: only a committed WorldStore version is reported */}
          {outcome && (
            <div
              className={`p-3 rounded-lg border flex items-start gap-2.5 ${
                outcome.status === "succeeded"
                  ? "border-[var(--success)]/50 bg-[var(--success-subtle)] text-[var(--success)]"
                  : "border-[var(--warning)]/50 bg-[var(--warning-subtle)] text-[var(--warning)]"
              }`}
            >
              {outcome.status === "succeeded" ? (
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
              ) : (
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              )}
              <div className="space-y-1 min-w-0">
                <div className="font-semibold text-xs">
                  {outcome.status === "succeeded"
                    ? "Room construction finished"
                    : "Version adopted with degraded stages"}
                </div>
                <div className="text-[11px] leading-relaxed font-mono break-all">
                  WorldStore version {outcome.versionId}
                </div>
                {outcome.degraded.length > 0 && (
                  <ul className="text-[11px] leading-relaxed list-disc list-inside">
                    {outcome.degraded.map((reason) => (
                      <li key={reason}>{reason}</li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-5 h-14 border-t border-[var(--border)] bg-[var(--bg-surface)]">
          <div className="flex items-center gap-2 font-mono text-[11px]">
            <span className="text-[var(--text-tertiary)]">Status:</span>
            <span
              className={`font-semibold uppercase ${
                jobStatus === "succeeded"
                  ? "text-[var(--success)]"
                  : jobStatus === "partial"
                  ? "text-[var(--warning)]"
                  : jobStatus === "running"
                  ? "text-[var(--accent)]"
                  : jobStatus === "queued"
                  ? "text-[var(--warning)]"
                  : jobStatus === "failed"
                  ? "text-[var(--error)]"
                  : jobStatus === "cancelled"
                  ? "text-[var(--text-secondary)]"
                  : "text-[var(--text-tertiary)]"
              }`}
            >
              {jobStatus === "idle" ? "READY" : jobStatus}
            </span>
            {outcome?.versionId && (
              <span className="text-[var(--text-secondary)]">· {outcome.versionId}</span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={running ? handleCancel : onClose}
              disabled={running && (cancelling || jobStatus === "cancelled")}
              className="px-3.5 py-1.5 rounded text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {running ? (cancelling ? "Cancelling…" : "Cancel") : outcome ? "Close" : "Cancel"}
            </button>
            {outcome ? (
              <button
                type="button"
                onClick={() => {
                  onReconstructionSuccess?.();
                  onClose();
                }}
                className="flex items-center gap-1.5 px-4 py-1.5 rounded text-xs font-semibold bg-[var(--success)] text-[var(--bg-base)] hover:bg-[var(--success)] transition-colors cursor-pointer"
              >
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Inspect Reconstructed World</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleRunPipeline}
                disabled={running}
                className="flex items-center gap-1.5 px-4 py-1.5 rounded text-xs font-semibold bg-[var(--primary)] text-on-primary hover:bg-[var(--primary-hover)] transition-colors disabled:opacity-50 cursor-pointer"
              >
                {running ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    <span>Executing...</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5 fill-current" />
                    <span>Start Reconstruction</span>
                  </>
                )}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
