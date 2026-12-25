"use client";

import { AlertTriangle, Info } from "lucide-react";
import { cn } from "@/lib/utils";
import type { PathNode, PlacePath } from "@/lib/places/place-path-model";

/**
 * Place breadcrumb (spec 36 §16 / PL05 — "Where am I").
 *
 * Two short rows above the Studio viewport:
 *
 *   *Physical:*  Room › Storey › Building   (the world itself)
 *   *Administrative:* City › District › State › Country  (border data)
 *
 * Uncertain levels read `District: A or B?` with the reason on hover; missing
 * levels are left out, never guessed. A world without a position shows
 * `Place on map`. Clicking a level opens its card: source, licence and year.
 */
export interface PlacePathProps {
  path: PlacePath;
  onLevelOpen?: (node: PathNode) => void;
  className?: string;
}

function levelChip(node: PathNode): React.ReactNode {
  if (!node.source) return null;
  const parts = [node.source.name, node.source.licence, node.source.year].filter(Boolean);
  if (parts.length === 0) return null;
  return (
    <span className="ml-1 inline-flex items-center gap-1 rounded border border-line bg-elevated px-1.5 py-0.5 text-[9px] text-fg-muted" title={`${node.source.name} · ${parts.join(" · ")}`}>
      <Info className="h-3 w-3 shrink-0" aria-hidden />
      {parts.join(" · ")}
    </span>
  );
}

function row({ title, nodes, onLevelOpen }: { title: string; nodes: PathNode[]; onLevelOpen?: (node: PathNode) => void }): React.ReactNode {
  if (nodes.length === 0) return null;
  return (
    <div className="flex items-center gap-1.5 text-[11px]">
      <span className="text-fg-muted uppercase tracking-wider text-[9px] font-medium">{title}</span>
      {nodes.map((node, i) => (
        <span key={node.id || i} className="flex items-center gap-1.5">
          <button
            type="button"
            role="button"
            aria-label={node.certain ? node.label : `${node.label} — ${node.reason ?? "uncertain"}`}
            title={node.reason ? `${node.label}: ${node.reason}` : undefined}
            onClick={() => onLevelOpen?.(node)}
            className={cn(
              "rounded border px-2 py-0.5 text-xs font-medium transition-colors cursor-pointer",
              node.certain
                ? "border-line bg-elevated text-fg hover:bg-line hover:text-fg"
                : "border-warning/50 bg-warning-subtle text-warning hover:bg-warning/20 hover:text-warning",
            )}
            disabled={!node.certain}
          >
            {node.label}
          </button>
          {levelChip(node)}
          {i < nodes.length - 1 && <span className="text-fg-muted" aria-hidden>›</span>}
        </span>
      ))}
    </div>
  );
}

export default function PlacePath({ path, onLevelOpen, className }: PlacePathProps) {
  return (
    <aside className={cn("flex flex-col gap-1.5 border-b border-line bg-surface px-3", className)}>
      {path.hasPosition ? (
        <>
          {row({ title: "Physical", nodes: path.physicalRow, onLevelOpen })}
          {row({ title: "Administrative", nodes: path.administrativeRow, onLevelOpen })}
        </>
      ) : (
        <div className="flex items-center gap-2 rounded border border-line bg-elevated px-2 py-1.5 text-xs text-fg-muted">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />
          <span>{path.noPositionMessage}</span>
        </div>
      )}
    </aside>
  );
}
