"use client";

import React, { useMemo, useState } from "react";
import { AlertTriangle, Check, Plus, RotateCcw, Trash2 } from "lucide-react";
import type { Entity, WorldIR } from "@/types/worldir";
import { geometryUnitContext } from "@/lib/inspector/entity-facts";
import {
  buildRoomBoundaryCorrectionPayload,
  createRoomBoundaryDraft,
  deleteBoundaryVertex,
  extractRoomBoundaryFromEntity,
  insertBoundaryVertex,
  moveBoundaryVertex,
  revertRoomBoundaryDraft,
} from "@/lib/studio/room-boundary-model";

interface RoomBoundaryEditorProps {
  entity: Entity;
  world: WorldIR | null;
  disabled?: boolean;
  onCommitCorrection: (
    entityId: string,
    changes: Record<string, unknown>,
    commitMessage: string,
  ) => Promise<unknown>;
  onCommitted?: () => void;
}

export default function RoomBoundaryEditor({
  entity,
  world,
  disabled = false,
  onCommitCorrection,
  onCommitted,
}: RoomBoundaryEditorProps) {
  const extracted = useMemo(() => extractRoomBoundaryFromEntity(entity), [entity]);
  const unitCtx = useMemo(() => geometryUnitContext(null, world), [world]);

  const [draft, setDraft] = useState(() =>
    extracted ? createRoomBoundaryDraft(entity.id, extracted.vertices, extracted.elevationY) : null,
  );
  const extractedKey = useMemo(
    () => (extracted ? JSON.stringify([entity.id, extracted.elevationY, extracted.vertices]) : ""),
    [entity.id, extracted],
  );
  // A different room or a freshly committed polygon replaces the unsaved draft.
  const [draftKey, setDraftKey] = useState(extractedKey);
  if (draftKey !== extractedKey) {
    setDraftKey(extractedKey);
    setDraft(
      extracted ? createRoomBoundaryDraft(entity.id, extracted.vertices, extracted.elevationY) : null,
    );
  }
  const [snapGrid, setSnapGrid] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  if (!extracted || !draft) {
    return (
      <p className="text-[11px] text-[var(--text-tertiary)]">
        No canonical room footprint polygon (`footprint_polygon_xyz_m`) recorded for this room.
      </p>
    );
  }

  const xs = draft.vertices.map((v) => v.x);
  const zs = draft.vertices.map((v) => v.z);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minZ = Math.min(...zs);
  const maxZ = Math.max(...zs);
  const pad = Math.max((maxX - minX) * 0.15, (maxZ - minZ) * 0.15, 0.5);
  const vx = minX - pad;
  const vz = minZ - pad;
  const vw = maxX - minX + pad * 2;
  const vh = maxZ - minZ + pad * 2;

  const handleSubmit = async () => {
    if (!draft.validation.valid || !draft.dirty || disabled) return;
    setSubmitting(true);
    setError(null);
    setSavedMsg(null);
    try {
      const payload = buildRoomBoundaryCorrectionPayload(draft);
      await onCommitCorrection(entity.id, payload, `Edit room boundary for ${entity.name || entity.id}`);
      setSavedMsg("Boundary correction committed.");
      onCommitted?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save room boundary correction.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-2.5 rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-3 text-xs" data-testid="room-boundary-editor">
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          Room Boundary Draft ({draft.vertices.length} vertices)
        </span>
        <label className="flex items-center gap-1 text-[10px] text-[var(--text-secondary)] cursor-pointer">
          <input
            type="checkbox"
            checked={snapGrid}
            onChange={(e) => setSnapGrid(e.target.checked)}
            className="accent-[var(--accent)]"
          />
          Snap 0.05{unitCtx.unitLabel}
        </label>
      </div>

      {/* Live SVG Preview */}
      <svg
        viewBox={`${vx} ${vz} ${vw} ${vh}`}
        className="h-32 w-full rounded border border-[var(--border)] bg-[var(--bg-base)]"
        aria-label="Room boundary polygon preview"
      >
        <polygon
          points={draft.vertices.map((v) => `${v.x},${v.z}`).join(" ")}
          fill={draft.validation.valid ? "rgba(59, 130, 246, 0.18)" : "rgba(239, 68, 68, 0.2)"}
          stroke={draft.validation.valid ? "var(--accent)" : "var(--error)"}
          strokeWidth={Math.max(vw, vh) * 0.015}
        />
        {draft.vertices.map((v, i) => (
          <circle
            key={i}
            cx={v.x}
            cy={v.z}
            r={Math.max(vw, vh) * 0.025}
            fill="var(--text-primary)"
          />
        ))}
      </svg>

      {/* Metrics */}
      <div className="flex items-center justify-between font-mono text-[10px] text-[var(--text-secondary)]">
        <span>Area: {draft.area.toFixed(2)} {unitCtx.unitLabel}²</span>
        <span>Perimeter: {draft.perimeter.toFixed(2)} {unitCtx.unitLabel}</span>
      </div>

      {/* Validation Errors */}
      {!draft.validation.valid && (
        <div role="alert" className="rounded border border-[var(--error)]/40 bg-[var(--error-subtle)] p-2 text-[11px] text-[var(--error)] space-y-0.5">
          {draft.validation.errors.map((err) => (
            <div key={err} className="flex items-center gap-1">
              <AlertTriangle className="h-3 w-3 shrink-0" />
              <span>{err}</span>
            </div>
          ))}
        </div>
      )}

      {/* Vertex Table */}
      <div className="max-h-36 space-y-1 overflow-y-auto pr-1">
        {draft.vertices.map((v, i) => (
          <div key={i} className="flex items-center gap-1 font-mono text-[10px]">
            <span className="w-5 text-[var(--text-tertiary)]">#{i + 1}</span>
            <input
              type="number"
              step="0.05"
              aria-label={`Vertex ${i + 1} X`}
              value={Number(v.x.toFixed(3))}
              disabled={disabled || submitting}
              onChange={(e) => {
                const nx = Number(e.target.value);
                if (!Number.isFinite(nx)) return;
                setDraft(moveBoundaryVertex(draft, i, { x: nx, z: v.z }, snapGrid ? { gridStep: 0.05 } : undefined));
              }}
              className="h-6 w-20 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-1 text-[var(--text-primary)]"
            />
            <input
              type="number"
              step="0.05"
              aria-label={`Vertex ${i + 1} Z`}
              value={Number(v.z.toFixed(3))}
              disabled={disabled || submitting}
              onChange={(e) => {
                const nz = Number(e.target.value);
                if (!Number.isFinite(nz)) return;
                setDraft(moveBoundaryVertex(draft, i, { x: v.x, z: nz }, snapGrid ? { gridStep: 0.05 } : undefined));
              }}
              className="h-6 w-20 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-1 text-[var(--text-primary)]"
            />
            <button
              type="button"
              title="Insert midpoint vertex after this vertex"
              aria-label={`Insert vertex after ${i + 1}`}
              disabled={disabled || submitting}
              onClick={() => setDraft(insertBoundaryVertex(draft, i))}
              className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <Plus className="h-3 w-3" />
            </button>
            <button
              type="button"
              title="Delete vertex"
              aria-label={`Delete vertex ${i + 1}`}
              disabled={disabled || submitting || draft.vertices.length <= 3}
              onClick={() => setDraft(deleteBoundaryVertex(draft, i))}
              className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--error)] disabled:opacity-30 cursor-pointer"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>
        ))}
      </div>

      {error && <p className="text-[11px] text-[var(--error)] font-mono">{error}</p>}
      {savedMsg && (
        <p className="flex items-center gap-1 text-[11px] text-[var(--success)]">
          <Check className="h-3 w-3" />
          <span>{savedMsg}</span>
        </p>
      )}

      {/* Actions */}
      <div className="flex items-center gap-2 pt-1">
        <button
          type="button"
          disabled={!draft.dirty || submitting}
          onClick={() => setDraft(revertRoomBoundaryDraft(draft))}
          className="flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-40 cursor-pointer"
        >
          <RotateCcw className="h-3 w-3" />
          Revert
        </button>
        <button
          type="button"
          disabled={!draft.dirty || !draft.validation.valid || disabled || submitting}
          onClick={handleSubmit}
          className="flex-1 rounded bg-[var(--primary)] px-2.5 py-1 text-[11px] font-semibold text-on-primary hover:bg-[var(--primary-hover)] disabled:opacity-40 cursor-pointer"
        >
          {submitting ? "Saving…" : "Commit boundary"}
        </button>
      </div>
    </div>
  );
}
