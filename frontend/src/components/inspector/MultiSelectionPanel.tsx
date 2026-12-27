"use client";

import { useState } from "react";
import { mergeEntities } from "@/lib/api/corrections";
import { isStaleVersionError } from "./CorrectionActions";
import {
  Merge,
  X,
} from "lucide-react";
import type { Entity, WorldIR } from "@/types/worldir";
import {
  displayName,
  kindLabel,
} from "@/lib/inspector/entity-facts";
import {
  SectionTitle,
} from "./InspectorParts";


export function MultiSelectionPanel({
  world,
  worldId,
  activeVersion,
  selectedEntityIds,
  isHistoricalVersion,
  canEdit,
  onSelectEntity,
  onSelectEntities,
  onVersionMutated,
}: {
  world: WorldIR;
  worldId: string;
  activeVersion?: string;
  selectedEntityIds: string[];
  isHistoricalVersion: boolean;
  /** the Studio is in Edit mode */
  canEdit: boolean;
  onSelectEntity: (id: string | null) => void;
  onSelectEntities?: (ids: string[]) => void;
  onVersionMutated?: () => void;
}) {
  const [merging, setMerging] = useState(false);
  const [mergeError, setMergeError] = useState<string | null>(null);
  const [mergeSuccess, setMergeSuccess] = useState<string | null>(null);
  const [reason, setReason] = useState("Merge multi-selected entities");

  const selected = selectedEntityIds
    .map((id) => world.entities[id])
    .filter((e): e is Entity => Boolean(e));

  const primary = selected[0] ?? null;
  const secondaries = selected.slice(1);

  const [confirmMerge, setConfirmMerge] = useState(false);

  const handleMerge = async () => {
    if (!primary || secondaries.length === 0 || isHistoricalVersion) return;
    const base = activeVersion;
    if (!base) {
      setMergeError("Cannot merge: this world has no committed version yet.");
      return;
    }
    setMerging(true);
    setMergeError(null);
    setMergeSuccess(null);
    try {
      const res = await mergeEntities({
        worldId,
        primaryEntityId: primary.id,
        secondaryEntityIds: secondaries.map((s) => s.id),
        note: reason || "Merge multi-selected entities",
        parentVersionId: base,
      });
      setMergeSuccess(`Merged into ${primary.name || primary.id} (version ${res.version_id.slice(0, 8)}).`);
      setConfirmMerge(false);
      onSelectEntities?.([primary.id]);
      onSelectEntity(primary.id);
      onVersionMutated?.();
    } catch (err) {
      const stale = isStaleVersionError(err);
      setMergeError(
        stale
          ? "Stale version conflict: reload the latest version before merging."
          : err instanceof Error
          ? err.message
          : "Merge failed.",
      );
    } finally {
      setMerging(false);
    }
  };

  return (
    <div className="flex flex-col h-full overflow-hidden">
      <header className="shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] px-4 py-3 flex items-center justify-between gap-2">
        <div>
          <h2 className="text-[14px] font-semibold text-[var(--text-primary)]">
            {selected.length} entities selected
          </h2>
          <p className="text-[11px] text-[var(--text-secondary)]">
            Shift+click in 3D to add or remove
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            onSelectEntities?.([]);
            onSelectEntity(null);
          }}
          className="rounded px-2 py-1 text-[11px] border border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
        >
          Clear
        </button>
      </header>

      <div className="flex-1 overflow-y-auto px-4 py-4 space-y-4 text-xs">
        {mergeError && (
          <div role="alert" className="rounded border border-[var(--error)]/40 bg-[var(--error-subtle)] p-2.5 text-[11px] text-[var(--error)]">
            {mergeError}
          </div>
        )}
        {mergeSuccess && (
          <div role="status" className="rounded border border-[var(--success)]/40 bg-[var(--success-subtle)] p-2.5 text-[11px] text-[var(--success)]">
            {mergeSuccess}
          </div>
        )}

        <div className="space-y-1.5">
          <SectionTitle>Selected items</SectionTitle>
          {selected.map((ent, idx) => (
            <div
              key={ent.id}
              className="flex items-center justify-between gap-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5"
            >
              <button
                type="button"
                onClick={() => {
                  onSelectEntities?.([ent.id]);
                  onSelectEntity(ent.id);
                }}
                className="min-w-0 flex-1 text-left cursor-pointer hover:underline"
              >
                <span className="font-medium text-[var(--text-primary)] truncate block">
                  {displayName(ent)}
                </span>
                <span className="text-[10px] font-mono text-[var(--text-tertiary)]">
                  {kindLabel(ent)} {idx === 0 ? "· primary" : ""}
                </span>
              </button>
              <button
                type="button"
                aria-label={`Remove ${displayName(ent)} from selection`}
                onClick={() => {
                  const next = selectedEntityIds.filter((x) => x !== ent.id);
                  onSelectEntities?.(next);
                  onSelectEntity(next.length > 0 ? next[next.length - 1] : null);
                }}
                className="p-1 text-[var(--text-tertiary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ))}
        </div>

        {canEdit && (
          <div className="space-y-2 rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-3">
            <SectionTitle>Batch action</SectionTitle>
            {isHistoricalVersion && (
              <p className="text-[11px] text-[var(--warning)]">
                Viewing a historical version (read-only). Return to the current version to merge.
              </p>
            )}
            <input
              type="text"
              aria-label="Reason for merge"
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="Reason for merge"
              className="w-full h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] font-mono"
            />
            {!confirmMerge ? (
              <button
                type="button"
                disabled={merging || isHistoricalVersion || secondaries.length === 0 || !activeVersion}
                title={!activeVersion ? "Requires a committed version" : undefined}
                onClick={() => setConfirmMerge(true)}
                className="w-full py-1.5 rounded bg-[var(--primary)] hover:bg-[var(--primary-hover)] text-on-primary font-medium text-xs flex items-center justify-center gap-1.5 disabled:opacity-40 cursor-pointer"
              >
                <Merge className="h-3.5 w-3.5" />
                <span>{`Merge ${secondaries.length} into ${primary ? displayName(primary) : "primary"}`}</span>
              </button>
            ) : (
              <div className="space-y-2 rounded border border-[var(--warning)]/40 bg-[var(--warning-subtle)] p-2 text-[11px]">
                <p className="text-[var(--warning)]">
                  Merge {secondaries.length} {secondaries.length === 1 ? "entity" : "entities"} into {primary ? displayName(primary) : "primary"}? This commits a new version.
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setConfirmMerge(false)}
                    className="flex-1 py-1 rounded border border-[var(--border)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={merging || isHistoricalVersion || secondaries.length === 0 || !activeVersion}
                    onClick={handleMerge}
                    className="flex-1 py-1 rounded bg-[var(--warning)] font-semibold text-on-accent hover:opacity-90 disabled:opacity-40 cursor-pointer"
                  >
                    {merging ? "Merging…" : "Confirm merge"}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
