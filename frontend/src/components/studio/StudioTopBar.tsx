"use client";

import { ArrowRight, Clock, RefreshCw, Share2, Download, MoreVertical } from "lucide-react";
import Link from "next/link";
import { cn } from "@/lib/utils";

export type StudioMode = "inspect" | "edit" | "review";

export interface StudioTopBarProps {
  /** Breadcrumb: world name and version label. */
  worldName: string;
  versionLabel: string;
  /** Whether the viewport is on a historical (read-only) version. */
  viewingCurrent: boolean;
  onReturnToCurrent: () => void;
  /** Live job chip: null when idle. */
  job: { stage: string } | null;
  /** Presence avatars (URLs). */
  presences: string[];
  /** Current edit mode. */
  mode: StudioMode;
  onSetMode: (mode: StudioMode) => void;
  hasPendingReview: boolean;
  onShare: () => void;
  onExport: () => void;
  onOverflow: () => void;
}

const MODES: { id: StudioMode; label: string }[] = [
  { id: "inspect", label: "Inspect" },
  { id: "edit", label: "Edit" },
  { id: "review", label: "Review" },
];

export function StudioTopBar({
  worldName,
  versionLabel,
  viewingCurrent,
  onReturnToCurrent,
  job,
  presences,
  mode,
  onSetMode,
  hasPendingReview,
  onShare,
  onExport,
  onOverflow,
}: StudioTopBarProps) {
  return (
    <header className="z-30 flex h-10 shrink-0 items-center justify-between gap-2 border-b border-line bg-surface px-3">
      {/* Left: studio identity, world, version */}
      <div className="flex min-w-0 items-center gap-2">
        <span className="hidden shrink-0 text-xs font-semibold tracking-wide text-fg sm:inline">Reality Studio</span>
        <span className="hidden text-fg-muted sm:inline">/</span>
        <span className="max-w-[160px] truncate text-xs font-medium text-fg sm:max-w-[260px]">
          {worldName ?? "No World Selected"}
        </span>
        <span className="hidden shrink-0 rounded border border-accent-border bg-accent-subtle px-1.5 font-mono text-[10px] text-accent md:inline">
          {versionLabel}
        </span>
        {!viewingCurrent && (
          <button
            type="button"
            onClick={onReturnToCurrent}
            data-testid="return-current-version"
            title="Viewing a historical version (read-only). Click to return to current."
            className="hidden shrink-0 rounded border border-warning/50 bg-warning-subtle px-1.5 py-0.5 text-[10px] font-medium text-warning hover:opacity-90 md:inline cursor-pointer"
          >
            Historical · Return to current
          </button>
        )}
      </div>

      {/* Centre: mode segmented control + live job chip */}
      <div className="flex items-center gap-2">
        <div className="flex items-center rounded border border-line bg-base p-0.5">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onSetMode(m.id)}
              aria-pressed={mode === m.id}
              className={cn(
                "flex h-6 items-center gap-1.5 rounded px-2.5 text-xs font-medium cursor-pointer",
                mode === m.id ? "bg-accent-subtle text-accent" : "text-fg-muted hover:text-fg",
              )}
            >
              {m.label}
            </button>
          ))}
        </div>
        {job && (
          <div className="flex items-center gap-1.5 rounded border border-line bg-elevated px-2 py-1">
            <Clock className="h-3.5 w-3.5 text-accent animate-ping" />
            <span className="text-xs font-medium text-fg">{job.stage}</span>
          </div>
        )}
      </div>

      {/* Right: presence avatars, Share, Export, overflow */}
      <div className="flex shrink-0 items-center gap-1">
        {presences.map((src, i) => (
          <img key={i} src={src} alt="" className="h-6 w-6 rounded-full border border-line bg-elevated" />
        ))}
        <button type="button" onClick={onShare} className="rounded p-1.5 text-fg-muted hover:text-fg" aria-label="Share" title="Share">
          <Share2 className="h-4 w-4" />
        </button>
        <button type="button" onClick={onExport} className="rounded p-1.5 text-fg-muted hover:text-fg" aria-label="Export" title="Export">
          <Download className="h-4 w-4" />
        </button>
        <button type="button" onClick={onOverflow} className="rounded p-1.5 text-fg-muted hover:text-fg" aria-label="More" title="More">
          <MoreVertical className="h-4 w-4" />
        </button>
      </div>
    </header>
  );
}
