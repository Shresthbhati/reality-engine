"use client";

import { useEffect, useState, type ReactNode } from "react";
import Link from "next/link";
import { Box, Columns2, Download, ImagePlus, LayoutGrid, Map as MapIcon, MapPinned, Redo2, Share2, Undo2 } from "lucide-react";
import { cn } from "@/lib/utils";
import { useApi } from "@/lib/api/hooks";
import { listProposals } from "@/lib/api/proposals";
import type { WorldStatus } from "@/lib/api/reconstructions";
import PlacePath from "@/components/studio/PlacePath";
import type { WorldIR } from "@/types/worldir";
import type { PeerPresence } from "@/lib/studio/collab-presence-model";
import { useStudioStore, type StudioMode } from "@/lib/workspace/studio-store";

type View = "3d" | "plan" | "split" | "map" | "map3d";
const VIEWS = [
  ["3d", "3D Studio", Box],
  ["plan", "2D Plan", LayoutGrid],
  ["split", "Plan + 3D", Columns2],
  ["map", "Map", MapIcon],
  ["map3d", "Map + 3D", MapPinned],
] as const;
const MODES: [StudioMode, string][] = [["inspect", "Inspect"], ["edit", "Edit"], ["review", "Review"]];

const GROUP = "shrink-0 items-center rounded border border-[var(--border)] bg-[var(--bg-base)] p-0.5";
const SEG = "flex h-6 shrink-0 items-center gap-1.5 whitespace-nowrap rounded px-2 text-xs font-medium cursor-pointer";
const ON = "bg-[var(--accent-subtle)] text-[var(--accent)]";
const OFF = "text-[var(--text-secondary)] hover:text-[var(--text-primary)]";
const BUTTON = "flex h-7 shrink-0 items-center gap-1 whitespace-nowrap rounded px-2 text-xs text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] disabled:opacity-30 disabled:hover:bg-transparent cursor-pointer";

/** The Studio's top bar (36_UI_SPEC §3): where you are, which version, which mode. It never launches a specialist tool. */
export default function StudioTopBar({
  worldId,
  worldName,
  world,
  selectedEntityId,
  status,
  versionText,
  selectedVersionId,
  viewingCurrent,
  onSelectVersion,
  savedBadge,
  view,
  onView,
  primary,
  history,
  onExport,
  children,
}: {
  worldId: string;
  worldName: string | null;
  /** the world and selection behind the "where am I" rows */
  world: WorldIR | null;
  selectedEntityId: string | null;
  status: WorldStatus | null;
  /** shown when the version list is not known */
  versionText: string;
  selectedVersionId: string | null;
  viewingCurrent: boolean;
  onSelectVersion: (id: string | null) => void;
  savedBadge: string | null;
  view: View;
  onView: (v: View) => void;
  primary: { label: string; run: () => void };
  history: { canUndo: boolean; canRedo: boolean; undoDesc: string | null; redoDesc: string | null; undo: () => void; redo: () => void };
  onExport: () => void;
  /** the ⋯ menu and the dialogs it opens */
  children: ReactNode;
}) {
  const mode = useStudioStore((s) => s.mode);
  const dispatch = useStudioStore((s) => s.dispatch);
  const modelVersionId = status?.model?.version_id ?? null;
  const { data: proposals, error: proposalsError } = useApi(() => listProposals(worldId), [worldId, modelVersionId]);
  const pending = !proposalsError && Boolean(proposals?.some((p) => p.status === "pending"));
  // Review ends with the last pending proposal.
  useEffect(() => {
    if (mode === "review" && proposals && !pending) dispatch({ type: "setMode", mode: "inspect" });
  }, [mode, proposals, pending, dispatch]);

  // Presence comes from the viewport, which owns the heartbeat.
  const [peers, setPeers] = useState<PeerPresence[]>([]);
  useEffect(() => {
    const on = (e: Event) => setPeers((e as CustomEvent<PeerPresence[]>).detail);
    window.addEventListener("collab-peers", on);
    return () => window.removeEventListener("collab-peers", on);
  }, []);

  const [shareNote, setShareNote] = useState<string | null>(null);
  const share = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setShareNote("Link copied");
    } catch {
      setShareNote("Could not copy the link");
    }
    setTimeout(() => setShareNote(null), 3000);
  };

  const versions = status?.versions ?? [];

  return (
    <header data-testid="studio-top-bar" className="z-30 flex h-12 shrink-0 items-center gap-2 border-b border-[var(--border)] bg-[var(--bg-surface)] px-3">
      <nav aria-label="Breadcrumb" className="flex min-w-0 flex-1 items-center gap-2">
        <Link href="/worlds" className="hidden shrink-0 text-xs font-semibold text-[var(--text-primary)] hover:underline xl:inline">Reality Studio</Link>
        <span aria-hidden="true" className="hidden text-[var(--text-tertiary)] xl:inline">/</span>
        <span aria-current="page" className="min-w-0 truncate text-xs font-medium text-[var(--text-primary)]">{worldName ?? "No World Selected"}</span>
        {worldId && <PlacePath worldId={worldId} world={world} selectedEntityId={selectedEntityId} />}
        {versions.length > 0 ? (
          <select
            aria-label="Version"
            value={selectedVersionId ?? modelVersionId ?? ""}
            onChange={(e) => onSelectVersion(e.target.value === modelVersionId ? null : e.target.value)}
            className="hidden h-6 max-w-[140px] shrink-0 rounded border border-[var(--accent-border)] bg-[var(--accent-subtle)] px-1 font-mono text-[10px] text-[var(--accent)] md:block"
          >
            {versions.map((v) => <option key={v.id} value={v.id}>{v.label}</option>)}
          </select>
        ) : (
          <span className="hidden shrink-0 font-mono text-[10px] text-[var(--text-tertiary)] md:inline">{versionText}</span>
        )}
        {!viewingCurrent && (
          <button
            type="button"
            onClick={() => onSelectVersion(null)}
            data-testid="return-current-version"
            title="Viewing a historical version (read-only). Click to return to current."
            className="hidden shrink-0 whitespace-nowrap rounded border border-[var(--warning)]/50 bg-[var(--warning-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--warning)] hover:opacity-90 md:inline cursor-pointer"
          >
            Historical · Return
          </button>
        )}
        {savedBadge && (
          <span role="status" data-testid="save-status-badge" className="hidden shrink-0 whitespace-nowrap rounded border border-[var(--success)]/40 bg-[var(--success-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--success)] xl:inline">
            Saved {savedBadge}
          </span>
        )}
        {status?.in_progress && (
          <span role="status" data-testid="job-chip" title={status.job?.stage ?? undefined} className="hidden min-w-0 truncate rounded border border-[var(--info)]/40 bg-[var(--info-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--info)] lg:inline">
            {status.state_label}{status.job?.stage ? ` · ${status.job.stage}` : ""}
          </span>
        )}
      </nav>

      <div role="group" aria-label="Mode" className={cn(GROUP, "hidden md:flex")}>
        {MODES.filter(([m]) => m !== "review" || pending).map(([m, label]) => (
          <button key={m} type="button" aria-pressed={mode === m} onClick={() => dispatch({ type: "setMode", mode: m }, { hasPendingReview: pending })} className={cn(SEG, mode === m ? ON : OFF)}>
            {label}
          </button>
        ))}
      </div>
      {mode === "review" && (
        <Link href={`/worlds/${encodeURIComponent(worldId)}/proposals`} className="hidden shrink-0 whitespace-nowrap text-xs text-[var(--accent)] underline md:inline">
          Open proposal
        </Link>
      )}
      <div role="group" aria-label="View" className={cn(GROUP, "flex")}>
        {VIEWS.map(([v, label, Icon]) => (
          <button key={v} type="button" aria-label={label} title={label} aria-pressed={view === v} onClick={() => onView(v)} className={cn(SEG, view === v ? ON : OFF)}>
            <Icon className="h-3.5 w-3.5" />
            <span className="hidden 2xl:inline">{label}</span>
          </button>
        ))}
      </div>

      {peers.length > 0 && (
        <ul aria-label="People here" className="hidden shrink-0 -space-x-1 sm:flex">
          {peers.slice(0, 4).map((p) => (
            <li key={p.client_id} aria-label={`${p.user_name} (${p.role})`} title={`${p.user_name} (${p.role})`} className="flex h-6 w-6 items-center justify-center rounded-full border bg-[var(--bg-elevated)] text-[10px] font-bold" style={{ borderColor: p.color, color: p.color }}>
              {p.user_name.slice(0, 1).toUpperCase()}
            </li>
          ))}
        </ul>
      )}

      <div className="flex shrink-0 items-center gap-1">
        <button type="button" onClick={primary.run} data-testid="add-photos" aria-label={primary.label} title={primary.label === "Add evidence" ? "Add photographs to improve this model" : primary.label} className="flex h-7 shrink-0 items-center gap-1 whitespace-nowrap rounded bg-[var(--primary)] px-2.5 text-xs font-semibold text-on-primary hover:bg-[var(--primary-hover)] cursor-pointer">
          <ImagePlus className="h-3.5 w-3.5" />
          <span className="hidden xl:inline">{primary.label}</span>
        </button>
        {mode === "edit" && (
          <>
            <button type="button" onClick={history.undo} disabled={!history.canUndo} aria-label="Undo" title={history.canUndo && history.undoDesc ? `Undo: ${history.undoDesc} (Ctrl+Z)` : "Undo (Ctrl+Z)"} className={BUTTON}>
              <Undo2 className="h-3.5 w-3.5" />
            </button>
            <button type="button" onClick={history.redo} disabled={!history.canRedo} aria-label="Redo" title={history.canRedo && history.redoDesc ? `Redo: ${history.redoDesc} (Ctrl+Y)` : "Redo (Ctrl+Y)"} className={BUTTON}>
              <Redo2 className="h-3.5 w-3.5" />
            </button>
          </>
        )}
        <button type="button" onClick={share} aria-label="Share" title="Copy a link to this world" className={BUTTON}>
          <Share2 className="h-3.5 w-3.5" />
          <span className="hidden 2xl:inline">Share</span>
        </button>
        <span role="status" className="shrink-0 whitespace-nowrap text-[10px] text-[var(--text-secondary)]">{shareNote}</span>
        <button type="button" onClick={onExport} aria-label="Export" title="Export" className={cn(BUTTON, "hidden sm:flex")}>
          <Download className="h-3.5 w-3.5" />
          <span className="hidden 2xl:inline">Export</span>
        </button>
        {children}
      </div>
    </header>
  );
}
