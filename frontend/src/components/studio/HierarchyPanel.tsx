"use client";

import React, { useMemo, useState } from "react";
import { ChevronRight, ChevronDown, Eye, EyeOff, LayoutList, Pin, Search, X } from "lucide-react";
import type { HierarchyData, HierarchyNode, HierarchyLevel } from "@/lib/studio/hierarchy-model";

interface HierarchyPanelProps {
  data: HierarchyData;
  onSelectEntity: (id: string) => void;
  onToggleVisibility: (id: string, visible: boolean) => void;
  onIsolate: (id: string | null) => void;
  onFrameEntity: (id: string) => void;
  selectedEntityId: string | null;
  hiddenEntityIds: ReadonlySet<string>;
  isolatedEntityId: string | null;
}

const LEVEL_ORDER: HierarchyLevel[] = ["city", "locality", "neighbourhood", "block", "parcel", "building", "floor", "room", "element", "other"];
const LEVEL_LABELS: Record<HierarchyLevel, string> = {
  city: "City", locality: "Locality", neighbourhood: "Neighbourhood", block: "Block",
  parcel: "Parcel", building: "Building", floor: "Floor", room: "Room", element: "Element", other: "Other",
};

export default function HierarchyPanel({
  data,
  onSelectEntity,
  onToggleVisibility,
  onIsolate,
  onFrameEntity,
  selectedEntityId,
  hiddenEntityIds,
  isolatedEntityId,
}: HierarchyPanelProps) {
  const [query, setQuery] = useState("");
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());
  const [levelFilter, setLevelFilter] = useState<HierarchyLevel | "all">("all");

  const filteredRoots = useMemo(() => {
    const q = query.toLowerCase().trim();
    const lf = levelFilter;
    const pass = (node: HierarchyNode): boolean => {
      const matchesQuery = !q || node.label.toLowerCase().includes(q) || node.type.toLowerCase().includes(q);
      const matchesLevel = lf === "all" || node.level === lf;
      return matchesQuery && matchesLevel;
    };
    const out: HierarchyNode[] = [];
    const walk = (nodes: HierarchyNode[]) => {
      for (const n of nodes) {
        if (pass(n)) out.push(n);
        walk(n.children);
      }
    };
    walk(data.roots);
    return out;
  }, [query, levelFilter, data.roots]);

  const isExpanded = (id: string) => expandedIds.has(id);
  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  const isVisible = (id: string) => !hiddenEntityIds.has(id);
  const isIsolated = (id: string) => isolatedEntityId === id;

  const handleToggleNodeVisibility = (id: string) => onToggleVisibility(id, !isVisible(id));
  const handleIsolate = (id: string) => onIsolate(isIsolated(id) ? null : id);
  const handleSelect = (id: string) => { onSelectEntity(id); onFrameEntity(id); };

  const renderNode = (node: HierarchyNode, depth: number) => {
    const vis = isVisible(node.id);
    const iso = isIsolated(node.id);
    const sel = selectedEntityId === node.id;
    const expanded = isExpanded(node.id);
    const hasChildren = node.children.length > 0;
    const pad = 14 * depth + 12;

    const labelClass = `truncate font-medium ${sel ? "text-[var(--text-primary)]" : "text-[var(--text-primary)]"}`;
    const levelClass = sel
      ? "flex-shrink-0 rounded border px-1 py-0 text-[9px] border-accent text-accent bg-[var(--accent-subtle)]"
      : "flex-shrink-0 rounded border px-1 py-0 text-[9px] border-border text-[var(--text-tertiary)]";
    const isoBtnClass = iso
      ? "p-0.5 rounded bg-[var(--info-subtle)] text-[var(--info)]"
      : "p-0.5 rounded text-[var(--text-tertiary)] hover:text-[var(--text-primary)]";
    const visBtn = vis ? <EyeOff className="w-3 h-3 opacity-60" /> : <Eye className="w-3 h-3" />;

    return (
      <>
        <div key={node.id} className="flex items-start gap-1 px-2 py-1.5 text-xs rounded-md cursor-pointer transition-colors hover:bg-[var(--bg-hover)]"
          style={{ paddingLeft: pad, opacity: (isolatedEntityId && !iso && !sel) ? 0.35 : 1 }}
          onClick={(e) => { e.stopPropagation(); handleSelect(node.id); }}
          title={`${node.label} · ${node.type} · ${node.level} · ${node.evidenceCount} evidence`}
          role="treeitem" aria-level={depth + 1} aria-expanded={expanded} aria-selected={sel}>
          <div className="flex items-center gap-1.5 shrink-0">
            {hasChildren ? (
              <button type="button" onClick={(e) => { e.stopPropagation(); toggleExpand(node.id); }}
                className="p-0.5 rounded text-[var(--text-tertiary)] hover:text-[var(--text-primary)]" aria-label="Toggle children">
                {expanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
              </button>
            ) : <div className="w-3 h-3" />}
            <div className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: sel ? "var(--accent)" : node.uncertain ? "var(--warning)" : "var(--text-tertiary)" }} />
            <Eye className={vis ? "w-3 h-3 text-[var(--text-secondary)]" : "w-3 h-3 text-[var(--text-tertiary)] opacity-50"} />
            {iso && <Pin className="w-3 h-3 text-[var(--info)]" />}
          </div>
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-1.5">
              <span className={labelClass}>{node.label}</span>
              <span className={levelClass}>{LEVEL_LABELS[node.level]}</span>
            </div>
            <div className="flex items-center gap-1 text-[9px] text-[var(--text-tertiary)]">
              <span>{node.type}</span>
              {node.provenance && <span className="text-[var(--text-tertiary)]">·</span>}
              {node.provenance && <span className="capitalize">{node.provenance.toLowerCase()}</span>}
              {node.evidenceCount > 0 && <span className="ml-1">· {node.evidenceCount} evidence</span>}
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button type="button" onClick={(e) => { e.stopPropagation(); handleToggleNodeVisibility(node.id); }}
              className="p-0.5 rounded text-[var(--text-tertiary)] hover:text-[var(--text-primary)]" aria-label={vis ? "Hide" : "Show"}>
              {visBtn}
            </button>
            <button type="button" onClick={(e) => { e.stopPropagation(); handleIsolate(node.id); }}
              className={isoBtnClass} aria-label="Isolate">
              <LayoutList className="w-3 h-3" />
            </button>
          </div>
        </div>
        {expanded && hasChildren && renderChildren(node, depth)}
      </>
    );
  };

  const renderChildren = (node: HierarchyNode, depth: number) => {
    const pad = 14 * depth + 14;
    return (
      <div className="pl-[calc(14px*__depth__+16px)]" style={{ paddingLeft: pad }} data-depth={depth}>
        {node.children.map((c) => renderNode(c, depth + 1))}
      </div>
    );
  };

  const levelBadges = useMemo(() => LEVEL_ORDER.map((l) => {
    const count = data.levels[l].length;
    const active = levelFilter === l;
    const badgeClass = active
      ? "rounded border px-2 py-0.5 text-[9px] border-accent text-accent bg-[var(--accent-subtle)]"
      : "rounded border px-2 py-0.5 text-[9px] border-border text-[var(--text-tertiary)] hover:text-[var(--text-primary)]";
    return (
      <button key={l} type="button" onClick={() => setLevelFilter(active ? "all" : l)}
        className={`flex-shrink-0 ${badgeClass}`}>
        {count}
      </button>
    );
  }), [levelFilter, data.levels]);

  return (
    <div className="flex h-full w-full flex-col bg-[var(--bg-base)] border-l border-[var(--border)] text-xs" data-testid="hierarchy-panel">
      <div className="flex shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--bg-surface)] px-3 py-2 text-xs">
        <div className="flex items-center gap-2">
          <LayoutList className="w-3.5 h-3.5 text-accent" />
          <span className="font-semibold text-[var(--text-primary)]">World Hierarchy</span>
        </div>
        <span className="rounded border border-[var(--border)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
          {data.totalEntities} entities
        </span>
      </div>

      <div className="flex shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] px-3 py-1.5">
        <div className="flex items-center gap-2">
          <Search className="w-3 h-3 text-[var(--text-tertiary)]" />
          <input type="text" placeholder="Filter entities…" value={query} onChange={(e) => setQuery(e.target.value)}
            className="flex-1 bg-transparent border-0 px-1 text-[var(--text-primary)] focus:ring-0" />
          <button type="button" onClick={() => setQuery("")} className="p-0.5 text-[var(--text-tertiary)] hover:text-[var(--text-primary)]" aria-label="Clear filter">
            <X className="w-3 h-3" />
          </button>
        </div>
        <div className="flex-1 flex items-end gap-1 overflow-x-auto pb-0.5 scrollbar-hide">
          <button type="button" onClick={() => setLevelFilter("all")}
            className={`rounded border px-2 py-0.5 text-[9px] ${levelFilter === "all" ? "border-accent text-accent bg-[var(--accent-subtle)]" : "border-border text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"}`}>
            All
          </button>
          {levelBadges}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-1" role="tree" aria-label="World entity hierarchy">
        {filteredRoots.length === 0 && (
          <div className="flex h-full items-center justify-center px-3 text-[var(--text-tertiary)] text-[11px]">
            No entities match the current filter.
          </div>
        )}
        {filteredRoots.map((root) => renderNode(root, 0))}
      </div>
    </div>
  );
}
