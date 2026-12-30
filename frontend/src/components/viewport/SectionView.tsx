"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Layers, Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import type { WorldIR } from "@/types/worldir";
import { buildSectionElevation, buildSectionCut, type SectionDirection } from "@/lib/viewport/section-model";
import type { FocusLink, ViewFocus } from "@/lib/viewport/linked-camera";

interface SectionViewProps {
  world: WorldIR | null;
  mode: "elevation" | "cut";
  direction?: SectionDirection;
  cutAxis?: "x" | "y" | "z";
  cutPosition?: number;
  selectedEntityId: string | null;
  onSelectEntity: (id: string) => void;
  hoveredEntityId?: string | null;
  onHoverEntity?: (id: string | null) => void;
  hiddenEntityIds?: ReadonlySet<string>;
  /** follow, and lead, the view the other panes show */
  link?: FocusLink;
}

const DIRECTION_LABELS: Record<SectionDirection, string> = {
  front: "Front Elevation",
  back: "Rear Elevation",
  left: "Left Elevation",
  right: "Right Elevation",
};

const KIND_STYLE: Record<string, { fill: string; stroke: string; strokeWidth: number }> = {
  building: { fill: "rgba(100, 116, 139, 0.10)", stroke: "#64748b", strokeWidth: 0.04 },
  level: { fill: "rgba(56, 189, 248, 0.12)", stroke: "#38bdf8", strokeWidth: 0.04 },
  room: { fill: "rgba(59, 130, 246, 0.08)", stroke: "#3b82f6", strokeWidth: 0.04 },
  wall: { fill: "rgba(245, 158, 11, 0.35)", stroke: "#f59e0b", strokeWidth: 0.05 },
  floor: { fill: "rgba(59, 130, 246, 0.10)", stroke: "#3b82f6", strokeWidth: 0.04 },
  ceiling: { fill: "rgba(139, 92, 246, 0.12)", stroke: "#8b5cf6", strokeWidth: 0.04 },
  roof: { fill: "rgba(99, 102, 241, 0.15)", stroke: "#6366f1", strokeWidth: 0.05 },
  door: { fill: "rgba(16, 185, 129, 0.40)", stroke: "#10b981", strokeWidth: 0.05 },
  window: { fill: "rgba(6, 182, 212, 0.40)", stroke: "#06b6d4", strokeWidth: 0.05 },
  stairs: { fill: "rgba(236, 72, 153, 0.30)", stroke: "#ec4899", strokeWidth: 0.05 },
  column: { fill: "rgba(234, 179, 8, 0.30)", stroke: "#eab308", strokeWidth: 0.05 },
  beam: { fill: "rgba(217, 119, 6, 0.30)", stroke: "#d97706", strokeWidth: 0.05 },
  object: { fill: "rgba(20, 184, 166, 0.25)", stroke: "#14b8a6", strokeWidth: 0.03 },
  furniture: { fill: "rgba(132, 204, 22, 0.22)", stroke: "#84cc16", strokeWidth: 0.03 },
  other: { fill: "rgba(148, 163, 184, 0.18)", stroke: "#94a3b8", strokeWidth: 0.03 },
};

export default function SectionView({
  world,
  mode,
  direction = "front",
  cutAxis = "z",
  cutPosition = 0,
  selectedEntityId,
  onSelectEntity,
  hoveredEntityId = null,
  onHoverEntity,
  hiddenEntityIds,
  link,
}: SectionViewProps) {
  const [zoom, setZoom] = useState(1);
  const [hoverCoord, setHoverCoord] = useState<{ a: number; b: number } | null>(null);
  const [focus, setFocus] = useState<ViewFocus | null>(() => link?.focus ?? null);
  useEffect(() => link?.join("section", setFocus), [link]);
  const drawing = useRef<SVGGElement>(null);

  const section = useMemo(() => {
    if (mode === "cut") {
      return buildSectionCut(world, cutAxis, cutPosition);
    }
    return buildSectionElevation(world, direction);
  }, [world, mode, direction, cutAxis, cutPosition]);

  const visibleItems = useMemo(
    () => (hiddenEntityIds ? section.items.filter((i) => !hiddenEntityIds.has(i.id)) : section.items),
    [section.items, hiddenEntityIds],
  );

  if (!section.bounds || visibleItems.length === 0) {
    const kindLabel = mode === "cut" ? `section at ${cutAxis}=${cutPosition.toFixed(1)}m` : DIRECTION_LABELS[direction];
    return (
      <div className="flex h-full w-full flex-col items-center justify-center bg-[var(--bg-base)] p-8 text-center" data-testid="section-view-empty">
        <Layers className="mb-3 h-8 w-8 text-[var(--text-tertiary)]" />
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">No Section Geometry Available</h3>
        <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">
          Reality Studio only draws sections from actual WorldIR entity bounding geometry.{" "}
          <strong>{kindLabel}</strong> intersects no entities yet.
        </p>
      </div>
    );
  }

  const pad = Math.max((section.bounds.maxA - section.bounds.minA) * 0.1, (section.bounds.maxB - section.bounds.minB) * 0.1, 0.5);
  const baseW = section.bounds.maxA - section.bounds.minA + pad * 2;
  const baseH = section.bounds.maxB - section.bounds.minB + pad * 2;
  const viewW = focus ? focus.widthM : baseW / zoom;
  const viewH = focus ? focus.widthM / 100 : baseH / zoom;
  const cx = focus ? focus.x : (section.bounds.minA + section.bounds.maxA) / 2;
  const cz = focus ? focus.z : (section.bounds.minB + section.bounds.maxB) / 2;
  const zoomBy = (factor: number) => {
    if (!focus) return setZoom((z) => Math.min(8, Math.max(0.5, z * factor)));
    const next = { ...focus, widthM: focus.widthM / factor };
    setFocus(next);
    link?.send("section", next);
  };
  const vx = cx - viewW / 2;
  const vz = cz - viewH / 2;

  return (
    <div className="relative flex h-full w-full flex-col bg-[var(--bg-base)]" data-testid="section-view">
      {/* Top bar */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--bg-surface)] px-3 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-[var(--text-primary)]">
            {mode === "cut" ? "Building Section" : DIRECTION_LABELS[direction]}
          </span>
          <span className="rounded border border-[var(--border)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
            {visibleItems.length} entities · {section.unitLabel}
          </span>
          {section.bounds && section.items.length > 0 && (
            <span className="rounded border border-[var(--border)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
              {mode === "cut" ? `cut ${cutAxis}=${cutPosition.toFixed(1)}m` : direction}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1">
          <button type="button" onClick={() => zoomBy(1.25)} aria-label="Zoom in section" className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer">
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button type="button" onClick={() => zoomBy(1 / 1.25)} aria-label="Zoom out section" className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer">
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button type="button" onClick={() => { setFocus(null); setZoom(1); }} aria-label="Reset section zoom" className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer">
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* SVG Section */}
      <div className="relative flex-1 overflow-hidden">
        <svg className="h-full w-full" viewBox={`${vx} ${vz} ${viewW} ${viewH}`} preserveAspectRatio="xMidYMid meet"
          onMouseMove={(e) => {
            const matrix = drawing.current?.getScreenCTM();
            if (!matrix) return;
            const at = new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix.inverse());
            setHoverCoord({ a: at.x, b: at.y });
          }}
          onMouseLeave={() => setHoverCoord(null)}
        >
          <g ref={drawing} transform={focus ? `rotate(${-focus.bearingDeg} ${cx} ${cz})` : undefined}>
            {visibleItems.map((item) => {
              const st = KIND_STYLE[item.type] ?? KIND_STYLE.other;
              const selected = item.id === selectedEntityId;
              const hovered = item.id === hoveredEntityId;
              const w = Math.max(item.maxA - item.minA, 0.06);
              const h = Math.max(item.maxB - item.minB, 0.06);
              const ptsAttr = item.polygon.map(([pa, pb]) => `${pa},${pb}`).join(" ");
              return (
                <g key={item.id} onClick={() => onSelectEntity(item.id)}
                  onMouseEnter={() => onHoverEntity?.(item.id)}
                  onMouseLeave={() => onHoverEntity?.(null)} className="cursor-pointer">
                  <polygon points={ptsAttr}
                    fill={selected ? "rgba(var(--accent-rgb, 56, 189, 248), 0.35)" : hovered ? "rgba(var(--accent-rgb, 56, 189, 248), 0.2)" : st.fill}
                    stroke={selected ? "var(--text-primary)" : hovered ? "var(--accent)" : st.stroke}
                    strokeWidth={selected ? st.strokeWidth * 2 : hovered ? st.strokeWidth * 1.5 : st.strokeWidth}
                    strokeDasharray={item.uncertain || item.isBoundingBoxOnly ? "0.12 0.08" : undefined} />
                  <text x={item.minA + w / 2} y={item.minB + h / 2} textAnchor="middle" dominantBaseline="central"
                    fontSize={Math.min(w, h) * 0.14} fill="var(--text-primary)" style={{ pointerEvents: "none" }}>
                    {item.label}
                  </text>
                </g>
              );
            })}
          </g>
        </svg>

        {hoverCoord && (
          <div className="pointer-events-none absolute bottom-3 left-3 rounded border border-[var(--border)] bg-[var(--bg-surface)]/90 px-2 py-1 font-mono text-[10px] text-[var(--text-secondary)]">
            A: {hoverCoord.a.toFixed(2)} · B: {hoverCoord.b.toFixed(2)} {section.unitLabel}
          </div>
        )}
      </div>
    </div>
  );
}
