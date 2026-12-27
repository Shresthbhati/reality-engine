"use client";

import { useEffect, useState } from "react";
import { GitCompare, X } from "lucide-react";
import { getWorldDiff } from "@/lib/api/worlds";
import type { WorldDiffDto, EntityDiffDto, GeometryDiffDto } from "@/lib/api/types";
import {
  filterEntityDiffsByCategory,
  summarizeDiffCategories,
  type DiffCategory,
} from "@/lib/studio/version-diff-model";

function formatDiffVal(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "object") {
    try {
      return JSON.stringify(v);
    } catch {
      return String(v);
    }
  }
  return String(v);
}

interface VersionOption {
  id: string;
  label?: string;
  commitMessage?: string;
  parentVersionId?: string | null;
}

interface VersionDiffModalProps {
  worldId: string;
  isOpen: boolean;
  onClose: () => void;
  baseVersion?: string;
  /** Real version id, or omitted to mean "current version" -- never the
   * literal string "latest", which is not a valid WorldStore version id
   * and always 404s. */
  headVersion?: string;
  versions?: VersionOption[];
  onSelectEntity?: (id: string) => void;
}

export default function VersionDiffModal({
  worldId,
  isOpen,
  onClose,
  baseVersion: baseProp = "",
  headVersion: headProp = "",
  versions = [],
  onSelectEntity,
}: VersionDiffModalProps) {
  const [selectedBase, setSelectedBase] = useState(baseProp);
  const [selectedHead, setSelectedHead] = useState(headProp);
  const [propSyncKey, setPropSyncKey] = useState(`${baseProp}::${headProp}::${isOpen}`);
  const currentKey = `${baseProp}::${headProp}::${isOpen}`;
  if (propSyncKey !== currentKey) {
    setPropSyncKey(currentKey);
    setSelectedBase(baseProp);
    setSelectedHead(headProp);
  }
  const baseVersion = selectedBase;
  const headVersion = selectedHead;
  const [diff, setDiff] = useState<WorldDiffDto | null>(null);
  const [category, setCategory] = useState<DiffCategory>("all");
  const [layoutMode, setLayoutMode] = useState<"table" | "side_by_side">("table");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    if (!worldId || !baseVersion) {
      Promise.resolve().then(() => {
        if (cancelled) return;
        setError("No base version specified. Create and commit world revisions to compare lineage differentials.");
        setLoading(false);
        setDiff(null);
      });
      return () => {
        cancelled = true;
      };
    }
    if (headVersion && baseVersion === headVersion) {
      Promise.resolve().then(() => {
        if (cancelled) return;
        setError("Select two different versions to compare.");
        setLoading(false);
        setDiff(null);
      });
      return () => {
        cancelled = true;
      };
    }
    Promise.resolve().then(() => {
      if (!cancelled) {
        setLoading(true);
        setError(null);
      }
    });
    getWorldDiff(worldId, baseVersion, headVersion)
      .then((data) => {
        if (cancelled) return;
        setDiff(data);
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err?.message || "No version differential available between these versions.");
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen, worldId, baseVersion, headVersion]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm select-none"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl max-h-[85vh] rounded-lg flex flex-col overflow-hidden bg-[var(--bg-surface)] border border-[var(--border)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 h-14 border-b border-[var(--border)] bg-[var(--bg-surface)]">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-md flex items-center justify-center bg-[var(--accent)]/10 text-[var(--accent)] border border-[var(--accent)]/20">
              <GitCompare className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-fg">WorldStore Version Comparison</h3>
              <p className="text-[11px] font-mono text-fg-muted">
                Comparing <span className="text-[var(--accent)]">{baseVersion || "—"}</span> → <span className="text-[var(--success)]">{headVersion || "HEAD (Current Version)"}</span>
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close version comparison"
            onClick={onClose}
            className="p-1.5 rounded-md text-fg-muted hover:text-fg hover:bg-elevated transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Version picker bar when multiple versions exist */}
        {versions.length > 1 && (
          <div className="flex flex-wrap items-center gap-3 px-5 py-2.5 border-b border-[var(--border-subtle)] bg-[var(--bg-base)] text-xs">
            <label className="flex items-center gap-1.5">
              <span className="text-[11px] text-fg-muted">Base:</span>
              <select
                aria-label="Base version"
                value={baseVersion}
                onChange={(e) => setSelectedBase(e.target.value)}
                className="h-7 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-2 font-mono text-[11px] text-fg"
              >
                {versions.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.label || v.id.slice(0, 8)} {v.commitMessage ? `— ${v.commitMessage.slice(0, 28)}` : ""}
                  </option>
                ))}
              </select>
            </label>
            <span className="text-fg-muted">→</span>
            <label className="flex items-center gap-1.5">
              <span className="text-[11px] text-fg-muted">Head:</span>
              <select
                aria-label="Head version"
                value={headVersion}
                onChange={(e) => setSelectedHead(e.target.value)}
                className="h-7 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-2 font-mono text-[11px] text-fg"
              >
                {versions.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.label || v.id.slice(0, 8)} {v.commitMessage ? `— ${v.commitMessage.slice(0, 28)}` : ""}
                  </option>
                ))}
              </select>
            </label>
          </div>
        )}

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5 text-xs">
          {loading ? (
            <div className="py-12 flex flex-col items-center justify-center gap-3">
              <div className="w-6 h-6 border-2 border-[var(--accent)] border-t-transparent rounded-full animate-spin" />
              <p className="text-fg-muted font-mono text-xs">Computing WorldStore geometric & semantic delta...</p>
            </div>
          ) : error ? (
            <div className="py-12 px-6 rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] text-center space-y-3">
              <div className="w-10 h-10 rounded-full bg-[var(--bg-elevated)] text-fg-muted mx-auto flex items-center justify-center border border-line/50">
                <GitCompare className="w-5 h-5 text-fg-muted" />
              </div>
              <div className="space-y-1">
                <h4 className="font-semibold text-fg">No Version Comparison Available</h4>
                <p className="text-fg-muted text-xs max-w-md mx-auto leading-relaxed">
                  {error}
                </p>
              </div>
            </div>
          ) : diff ? (
            <>
              {/* Summary Stats -- from the real WorldDiff.summary() */}
              <div className="grid grid-cols-4 gap-3">
                <div className="p-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <span className="text-[10px] text-fg-muted uppercase tracking-wider block">Modified Entities</span>
                  <span className="text-lg font-mono font-bold text-[var(--accent)] mt-0.5 block">
                    {diff.summary?.entities_modified ?? 0}
                  </span>
                </div>
                <div className="p-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <span className="text-[10px] text-fg-muted uppercase tracking-wider block">Added Entities</span>
                  <span className="text-lg font-mono font-bold text-[var(--success)] mt-0.5 block">
                    {diff.summary?.entities_added ?? 0}
                  </span>
                </div>
                <div className="p-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <span className="text-[10px] text-fg-muted uppercase tracking-wider block">Removed Entities</span>
                  <span className="text-lg font-mono font-bold text-fg-muted mt-0.5 block">
                    {diff.summary?.entities_removed ?? 0}
                  </span>
                </div>
                <div className="p-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <span className="text-[10px] text-fg-muted uppercase tracking-wider block">Geometry Changes</span>
                  <span className="text-lg font-mono font-bold text-[var(--success)] mt-0.5 block">
                    {diff.geometry_diffs?.length ?? 0}
                  </span>
                </div>
              </div>

              {/* Category Filter Bar */}
              {(() => {
                const counts = summarizeDiffCategories(diff);
                const filteredEntities = filterEntityDiffsByCategory(diff.entity_diffs || [], category);
                return (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter diff categories">
                        {([
                          ["all", `All (${counts.all})`],
                          ["classification", `Classification (${counts.classification})`],
                          ["relationships", `Relationships (${counts.relationships})`],
                          ["confidence", `Confidence (${counts.confidence})`],
                          ["provenance", `Provenance (${counts.provenance})`],
                          ["geometry", `Geometry (${counts.geometry})`],
                        ] as const).map(([cat, label]) => (
                          <button
                            key={cat}
                            type="button"
                            onClick={() => setCategory(cat)}
                            aria-pressed={category === cat}
                            className={`rounded border px-2 py-0.5 text-[10px] font-medium cursor-pointer ${
                              category === cat
                                ? "border-[var(--accent-border)] bg-[var(--accent-subtle)] text-[var(--accent)]"
                                : "border-[var(--border)] text-fg-muted hover:text-fg"
                            }`}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                      <div className="flex items-center rounded border border-[var(--border)] bg-[var(--bg-base)] p-0.5 text-[10px]">
                        <button
                          type="button"
                          onClick={() => setLayoutMode("table")}
                          aria-pressed={layoutMode === "table"}
                          className={`rounded px-2 py-0.5 cursor-pointer ${layoutMode === "table" ? "bg-[var(--accent-subtle)] text-[var(--accent)]" : "text-fg-muted"}`}
                        >
                          Table
                        </button>
                        <button
                          type="button"
                          onClick={() => setLayoutMode("side_by_side")}
                          aria-pressed={layoutMode === "side_by_side"}
                          className={`rounded px-2 py-0.5 cursor-pointer ${layoutMode === "side_by_side" ? "bg-[var(--accent-subtle)] text-[var(--accent)]" : "text-fg-muted"}`}
                        >
                          Side-by-Side
                        </button>
                      </div>
                    </div>

                    <h4 className="text-xs font-semibold uppercase tracking-wider text-fg-muted">
                      Entity Changes ({filteredEntities.length})
                    </h4>

                    {filteredEntities.length === 0 ? (
                      <p className="text-fg-subtle italic text-xs">No entity changes match this category.</p>
                    ) : (
                      filteredEntities.map((d: EntityDiffDto) => (
                    <div
                      key={d.entity_id}
                      className="p-4 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border)] space-y-3"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-fg text-sm">{d.entity_id}</span>
                          <span
                            className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                              d.kind === "added"
                                ? "text-[var(--success)] bg-[var(--success)]/10"
                                : d.kind === "removed"
                                ? "text-fg-muted bg-line/30"
                                : "text-[var(--accent)] bg-[var(--accent)]/10"
                            }`}
                          >
                            {d.kind.toUpperCase()}
                          </span>
                        </div>
                        {onSelectEntity && (
                          <button
                            type="button"
                            onClick={() => {
                              onSelectEntity(d.entity_id);
                              onClose();
                            }}
                            className="px-2.5 py-1 rounded text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)]/10 transition-colors"
                          >
                            Inspect in 3D →
                          </button>
                        )}
                      </div>

                      {d.changes.length > 0 && layoutMode === "table" && (
                        <div className="rounded bg-[var(--bg-surface)] border border-[var(--border)]/60 text-[11px] divide-y divide-line-subtle">
                          {d.changes.map((c) => (
                            <div key={c.field} className="grid grid-cols-3 gap-2 p-2.5">
                              <span className="text-fg-subtle font-mono">{c.field}</span>
                              <span className="font-mono text-fg-muted truncate" title={formatDiffVal(c.old)}>
                                {formatDiffVal(c.old)}
                              </span>
                              <span className="font-mono text-[var(--accent)] truncate" title={formatDiffVal(c.new)}>
                                {formatDiffVal(c.new)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                      {d.changes.length > 0 && layoutMode === "side_by_side" && (
                        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 text-[11px]">
                          <div className="rounded border border-[var(--border)]/60 bg-[var(--bg-surface)] p-2.5 space-y-1">
                            <span className="text-[10px] font-mono uppercase tracking-wider text-fg-muted block">
                              Base ({baseVersion ? baseVersion.slice(0, 8) : "prev"})
                            </span>
                            {d.changes.map((c) => (
                              <div key={c.field} className="font-mono text-fg-muted truncate" title={formatDiffVal(c.old)}>
                                <span className="text-fg-subtle">{c.field}:</span> {formatDiffVal(c.old)}
                              </div>
                            ))}
                          </div>
                          <div className="rounded border border-[var(--accent)]/30 bg-[var(--bg-surface)] p-2.5 space-y-1">
                            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--accent)] block">
                              Head ({headVersion ? headVersion.slice(0, 8) : "HEAD"})
                            </span>
                            {d.changes.map((c) => (
                              <div key={c.field} className="font-mono text-[var(--accent)] truncate" title={formatDiffVal(c.new)}>
                                <span className="text-fg-subtle">{c.field}:</span> {formatDiffVal(c.new)}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ))
                )}
                  </div>
                );
              })()}

              {(category === "all" || category === "geometry") && (diff.geometry_diffs || []).length > 0 && (
                <div className="space-y-3" data-testid="geometry-diffs-section">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-fg-muted">
                    Geometry Changes ({diff.geometry_diffs.length})
                  </h4>
                  {diff.geometry_diffs.map((g: GeometryDiffDto) => (
                    <div
                      key={g.geometry_id}
                      className="p-4 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border)] space-y-3"
                    >
                      <div className="flex items-center gap-2">
                        <span className="font-mono font-semibold text-fg text-sm">{g.geometry_id}</span>
                        <span
                          className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                            g.kind === "added"
                              ? "text-[var(--success)] bg-[var(--success)]/10"
                              : g.kind === "removed"
                              ? "text-fg-muted bg-line/30"
                              : "text-[var(--accent)] bg-[var(--accent)]/10"
                          }`}
                        >
                          {g.kind.toUpperCase()}
                        </span>
                      </div>
                      {g.changes.length > 0 && (
                        <div className="rounded bg-[var(--bg-surface)] border border-[var(--border)]/60 text-[11px] divide-y divide-line-subtle">
                          {g.changes.map((c) => (
                            <div key={c.field} className="grid grid-cols-3 gap-2 p-2.5">
                              <span className="text-fg-subtle font-mono">{c.field}</span>
                              <span className="font-mono text-fg-muted truncate" title={formatDiffVal(c.old)}>
                                {formatDiffVal(c.old)}
                              </span>
                              <span className="font-mono text-[var(--accent)] truncate" title={formatDiffVal(c.new)}>
                                {formatDiffVal(c.new)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : null}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-5 h-12 border-t border-[var(--border)] bg-[var(--bg-surface)] text-xs">
          <span className="font-mono text-fg-subtle">WorldStore Version Lineage Engine</span>
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-1.5 rounded-md font-medium text-fg bg-elevated hover:bg-line transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
