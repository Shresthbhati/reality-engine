"use client";

import { splitEntity } from "@/lib/api/corrections";
import { isApiError } from "@/lib/api/client";
import {
  Scissors,
} from "lucide-react";
import type { Entity, WorldIR } from "@/types/worldir";
import RoomBoundaryEditor from "@/components/studio/RoomBoundaryEditor";
import {
  buildOpeningHostCorrectionPayload,
  listHostWallOptions,
  validateOpeningHost,
} from "@/lib/studio/wall-opening-editor-model";


export function isStaleVersionError(err: unknown): boolean {
  if (isApiError(err) && (err.status === 409 || err.status === 428)) return true;
  const msg = err instanceof Error ? err.message.toLowerCase() : String(err).toLowerCase();
  return msg.includes("stale") || msg.includes("409") || msg.includes("precondition") || msg.includes("parent_version");
}

export function CorrectionActions({
  world,
  worldId,
  activeVersion,
  entity,
  isHistoricalVersion,
  commitMessage,
  submitting,
  setSubmitting,
  setCommitError,
  setCommitIsStale,
  setCommittedVersionResult,
  setCommittedSuccess,
  selectedHostWallId,
  setSelectedHostWallId,
  pendingSplitAxis,
  setPendingSplitAxis,
  setIsEditing,
  onSelectEntity,
  onCommitCorrection,
  onVersionMutated,
}: {
  world: WorldIR | null;
  worldId: string;
  activeVersion?: string;
  entity: Entity;
  isHistoricalVersion: boolean;
  commitMessage: string;
  submitting: boolean;
  setSubmitting: (v: boolean) => void;
  setCommitError: (v: string | null) => void;
  setCommitIsStale: (v: boolean) => void;
  setCommittedVersionResult: (v: { version_id: string; parent_version_id?: string }) => void;
  setCommittedSuccess: (v: boolean) => void;
  selectedHostWallId: string;
  setSelectedHostWallId: (v: string) => void;
  pendingSplitAxis: "x" | "y" | "z" | null;
  setPendingSplitAxis: (v: "x" | "y" | "z" | null) => void;
  setIsEditing: (v: boolean) => void;
  onSelectEntity: (id: string | null) => void;
  onCommitCorrection?: (
    entityId: string,
    changes: Record<string, unknown>,
    commitMessage: string
  ) => Promise<{ version_id: string; parent_version_id?: string; world_id?: string } | void>;
  onVersionMutated?: () => void;
}) {
  return (
    <>
      {entity.type.toLowerCase() === "room" && onCommitCorrection && (
        <RoomBoundaryEditor
          entity={entity}
          world={world}
          disabled={isHistoricalVersion}
          onCommitCorrection={onCommitCorrection}
          onCommitted={onVersionMutated}
        />
      )}

      {(entity.type.toLowerCase() === "door" || entity.type.toLowerCase() === "window" || entity.type.toLowerCase() === "opening") &&
        onCommitCorrection &&
        (() => {
          const hostOptions = listHostWallOptions(world);
          const hostCheck = validateOpeningHost(entity, selectedHostWallId, world);
          return (
            <div className="space-y-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-2" data-testid="opening-host-editor">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-secondary)] block">
                Host Wall Assignment
              </span>
              <div className="flex items-center gap-1.5">
                <select
                  aria-label="Host wall"
                  value={selectedHostWallId}
                  disabled={submitting || isHistoricalVersion}
                  onChange={(e) => setSelectedHostWallId(e.target.value)}
                  className="h-7 min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--bg-elevated)] px-2 text-xs text-[var(--text-primary)]"
                >
                  <option value="">Select host wall…</option>
                  {hostOptions.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={submitting || isHistoricalVersion || !hostCheck.valid}
                  onClick={async () => {
                    setSubmitting(true);
                    setCommitError(null);
                    setCommitIsStale(false);
                    try {
                      const payload = buildOpeningHostCorrectionPayload(entity, selectedHostWallId, world);
                      const res = await onCommitCorrection(
                        entity.id,
                        payload,
                        commitMessage || `Reassign ${entity.id} host wall to ${selectedHostWallId}`,
                      );
                      if (res && typeof res === "object" && "version_id" in res) {
                        setCommittedVersionResult({
                          version_id: res.version_id,
                          parent_version_id: (res as { parent_version_id?: string }).parent_version_id,
                        });
                      }
                      setCommittedSuccess(true);
                      onVersionMutated?.();
                    } catch (err) {
                      const stale = isStaleVersionError(err);
                      setCommitIsStale(stale);
                      setCommitError(err instanceof Error ? err.message : "Host reassignment failed.");
                    } finally {
                      setSubmitting(false);
                    }
                  }}
                  className="h-7 rounded bg-[var(--primary)] px-2.5 text-[11px] font-semibold text-on-primary hover:bg-[var(--primary-hover)] disabled:opacity-40 cursor-pointer"
                >
                  Assign
                </button>
              </div>
              {!hostCheck.valid && selectedHostWallId && (
                <p className="text-[10px] text-[var(--error)]">{hostCheck.error}</p>
              )}
            </div>
          );
        })()}

      {/* Split entity action (real backend WorldStore operation) */}
      <div className="space-y-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-[10px] font-medium text-[var(--text-secondary)]">
            <Scissors className="h-3 w-3 text-[var(--accent)]" />
            Split entity along axis
          </span>
          <div className="flex items-center gap-1">
            {(["x", "y", "z"] as const).map((axis) => (
              <button
                key={axis}
                type="button"
                data-testid={`split-axis-${axis}`}
                aria-label={`Split along ${axis.toUpperCase()} axis`}
                disabled={submitting || isHistoricalVersion || !activeVersion}
                title={!activeVersion ? "Requires a committed version" : `Split along ${axis.toUpperCase()} axis`}
                onClick={() => setPendingSplitAxis(pendingSplitAxis === axis ? null : axis)}
                className={`h-6 rounded border px-2 font-mono text-[10px] uppercase disabled:opacity-40 cursor-pointer ${
                  pendingSplitAxis === axis
                    ? "border-[var(--warning)] bg-[var(--warning-subtle)] text-[var(--warning)]"
                    : "border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-primary)] hover:border-[var(--accent)]"
                }`}
              >
                {axis}
              </button>
            ))}
          </div>
        </div>
        {pendingSplitAxis && (
          <div className="flex items-center justify-between gap-2 rounded border border-[var(--warning)]/40 bg-[var(--warning-subtle)] px-2 py-1 text-[10px]">
            <span className="text-[var(--warning)]">
              Confirm split along {pendingSplitAxis.toUpperCase()}?
            </span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setPendingSplitAxis(null)}
                className="rounded px-1.5 py-0.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                data-testid="confirm-split"
                disabled={submitting || isHistoricalVersion || !activeVersion}
                onClick={async () => {
                  if (!activeVersion) {
                    setCommitError("Cannot split: this world has no committed version yet.");
                    return;
                  }
                  const axis = pendingSplitAxis;
                  setSubmitting(true);
                  setCommitError(null);
                  setCommitIsStale(false);
                  try {
                    const res = await splitEntity({
                      worldId,
                      entityId: entity.id,
                      splitAxis: axis,
                      note: commitMessage || `Split ${entity.id} along ${axis.toUpperCase()}`,
                      parentVersionId: activeVersion,
                    });
                    setCommittedVersionResult({
                      version_id: res.version_id,
                    });
                    setCommittedSuccess(true);
                    setPendingSplitAxis(null);
                    setIsEditing(false);
                    onSelectEntity(null);
                    onVersionMutated?.();
                  } catch (err) {
                    const stale = isStaleVersionError(err);
                    setCommitIsStale(stale);
                    setCommitError(
                      stale
                        ? "Your view is out of date: reload the latest version before splitting."
                        : err instanceof Error
                        ? err.message
                        : "Split failed.",
                    );
                  } finally {
                    setSubmitting(false);
                  }
                }}
                className="rounded bg-[var(--warning)] px-2 py-0.5 font-semibold text-on-accent hover:opacity-90 disabled:opacity-40 cursor-pointer"
              >
                {submitting ? "Splitting…" : "Confirm split"}
              </button>
            </div>
          </div>
        )}
      </div>
    </>
  );
}
