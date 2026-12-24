"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Layers, Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import type { WorldIR } from "@/types/worldir";
import { buildFloorPlan, type FloorPlanItem } from "@/lib/studio/floor-plan-model";
import type { FocusLink, ViewFocus } from "@/lib/viewport/linked-camera";

interface FloorPlanViewProps {
  world: WorldIR | null;
  selectedEntityId: string | null;
  onSelectEntity: (id: string) => void;
  hoveredEntityId?: string | null;
  onHoverEntity?: (id: string | null) => void;
  storeyId?: string | null;
  onStoreyChange?: (id: string | null) => void;
  hiddenEntityIds?: ReadonlySet<string>;
  /** follow, and lead, the view the other panes show */
  link?: FocusLink;
}

const KIND_STYLE: Record<FloorPlanItem["kind"], { fill: string; stroke: string; strokeWidth: number }> = {
  room: { fill: "rgba(59, 130, 246, 0.08)", stroke: "rgba(59, 130, 246, 0.45)", strokeWidth: 0.04 },
  wall: { fill: "rgba(245, 158, 11, 0.35)", stroke: "#f59e0b", strokeWidth: 0.05 },
  door: { fill: "rgba(16, 185, 129, 0.4)", stroke: "#10b981", strokeWidth: 0.05 },
  window: { fill: "rgba(6, 182, 212, 0.4)", stroke: "#06b6d4", strokeWidth: 0.05 },
  furniture: { fill: "rgba(132, 204, 22, 0.22)", stroke: "#84cc16", strokeWidth: 0.03 },
  other: { fill: "rgba(148, 163, 184, 0.18)", stroke: "#94a3b8", strokeWidth: 0.03 },
};

export default function FloorPlanView({
  world,
  selectedEntityId,
  onSelectEntity,
  hoveredEntityId = null,
  onHoverEntity,
  storeyId: storeyIdProp,
  onStoreyChange,
  hiddenEntityIds,
  link,
}: FloorPlanViewProps) {
  const [internalStoreyId, setInternalStoreyId] = useState<string | null>(null);
  const storeyId = storeyIdProp !== undefined ? storeyIdProp : internalStoreyId;
  const setStoreyId = onStoreyChange ?? setInternalStoreyId;
  const [zoom, setZoom] = useState(1);
  const [hoverCoord, setHoverCoord] = useState<{ x: number; z: number } | null>(null);
  const [focus, setFocus] = useState<ViewFocus | null>(() => link?.focus ?? null);
  useEffect(() => link?.join("plan", setFocus), [link]);
  const drawing = useRef<SVGGElement>(null);

  const plan = useMemo(() => buildFloorPlan(world, storeyId), [world, storeyId]);
  const visibleItems = useMemo(
    () => (hiddenEntityIds ? plan.items.filter((i) => !hiddenEntityIds.has(i.id)) : plan.items),
    [plan.items, hiddenEntityIds],
  );

  if (!plan.bounds || plan.items.length === 0) {
    return (
      <div
        className="flex h-full w-full flex-col items-center justify-center bg-[var(--bg-base)] p-8 text-center"
        data-testid="floor-plan-empty"
      >
        <Layers className="mb-3 h-8 w-8 text-[var(--text-tertiary)]" />
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">No 2D Floor Plan Geometry Available</h3>
        <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">
          Reality Studio only draws floor plans from actual WorldIR entity bounding geometry. This world has no entities with recorded planar bounds yet.
        </p>
      </div>
    );
  }

  const pad = Math.max((plan.bounds.maxX - plan.bounds.minX) * 0.1, (plan.bounds.maxZ - plan.bounds.minZ) * 0.1, 0.5);
  const baseW = plan.bounds.maxX - plan.bounds.minX + pad * 2;
  const baseH = plan.bounds.maxZ - plan.bounds.minZ + pad * 2;
  // a shared focus fixes the width shown: a flat viewBox makes "meet" fit the width, whatever the pane's height
  const viewW = focus ? focus.widthM : baseW / zoom;
  const viewH = focus ? focus.widthM / 100 : baseH / zoom;
  const cx = focus ? focus.x : (plan.bounds.minX + plan.bounds.maxX) / 2;
  const cz = focus ? focus.z : (plan.bounds.minZ + plan.bounds.maxZ) / 2;
  const zoomBy = (factor: number) => {
    if (!focus) return setZoom((z) => Math.min(8, Math.max(0.5, z * factor)));
    const next = { ...focus, widthM: focus.widthM / factor };
    setFocus(next);
    link?.send("plan", next);
  };
  const vx = cx - viewW / 2;
  const vz = cz - viewH / 2;

  return (
    <div className="relative flex h-full w-full flex-col bg-[var(--bg-base)]" data-testid="floor-plan-view">
      {/* Top bar */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--bg-surface)] px-3 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-[var(--text-primary)]">2D Architectural Plan</span>
          <span className="rounded border border-[var(--border)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
            {plan.items.length} entities · {plan.unitLabel}{plan.isMetric ? "" : " (non-metric)"}
            {plan.coordinateFrame ? ` · ${plan.coordinateFrame}` : ""}
          </span>
          {plan.unknownFootprintCount > 0 && (
            <span
              data-testid="floor-plan-unknown-footprints"
              className="rounded border border-[var(--warning)]/40 bg-[var(--warning-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--warning)]"
            >
              {plan.unknownFootprintCount} without footprint
            </span>
          )}
          {plan.storeys.length > 0 && (
            <select
              aria-label="Filter storey"
              value={storeyId ?? ""}
              onChange={(e) => setStoreyId(e.target.value || null)}
              className="h-6 rounded border border-[var(--border)] bg-[var(--bg-base)] px-1.5 text-[11px] text-[var(--text-primary)]"
            >
              <option value="">All storeys ({plan.storeys.length})</option>
              {plan.storeys.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}{s.elevation !== null ? ` (${s.elevation.toFixed(1)} ${plan.unitLabel})` : ""}
                </option>
              ))}
            </select>
          )}
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => zoomBy(1.25)}
            aria-label="Zoom in floor plan"
            className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => zoomBy(1 / 1.25)}
            aria-label="Zoom out floor plan"
            className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => { setFocus(null); setZoom(1); }}
            aria-label="Reset floor plan zoom"
            className="rounded border border-[var(--border)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* SVG Plan */}
      <div className="relative flex-1 overflow-hidden">
        <svg
          className="h-full w-full"
          viewBox={`${vx} ${vz} ${viewW} ${viewH}`}
          preserveAspectRatio="xMidYMid meet"
          onMouseMove={(e) => {
            const matrix = drawing.current?.getScreenCTM();
            if (!matrix) return;
            const at = new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix.inverse());
            setHoverCoord({ x: at.x, z: at.y });
          }}
          onMouseLeave={() => setHoverCoord(null)}
        >
          <g ref={drawing} transform={focus ? `rotate(${-focus.bearingDeg} ${cx} ${cz})` : undefined}>
          {visibleItems.map((item) => {
            const st = KIND_STYLE[item.kind];
            const selected = item.id === selectedEntityId;
            const hovered = item.id === hoveredEntityId;
            const w = Math.max(item.maxX - item.minX, 0.06);
            const h = Math.max(item.maxZ - item.minZ, 0.06);
            const ptsAttr = item.polygon.map(([px, pz]) => `${px},${pz}`).join(" ");
            return (
              <g
                key={item.id}
                onClick={() => onSelectEntity(item.id)}
                onMouseEnter={() => onHoverEntity?.(item.id)}
                onMouseLeave={() => onHoverEntity?.(null)}
                className="cursor-pointer"
              >
                <polygon
                  points={ptsAttr}
                  fill={selected ? "rgba(var(--accent-rgb, 56, 189, 248), 0.35)" : hovered ? "rgba(var(--accent-rgb, 56, 189, 248), 0.2)" : st.fill}
                  stroke={selected ? "var(--text-primary)" : hovered ? "var(--accent)" : st.stroke}
                  strokeWidth={selected ? st.strokeWidth * 2 : hovered ? st.strokeWidth * 1.5 : st.strokeWidth}
                  strokeDasharray={item.uncertain || item.isBoundingBoxOnly ? "0.12 0.08" : undefined}
                />
                {item.kind === "room" && (
                  <text
                    x={item.minX + w / 2}
                    y={item.minZ + h / 2}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fontSize={Math.min(w, h) * 0.14}
                    fill="var(--text-primary)"
                    style={{ pointerEvents: "none" }}
                  >
                    {item.label}
                  </text>
                )}
              </g>
            );
          })}
          </g>
        </svg>

        {hoverCoord && (
          <div className="pointer-events-none absolute bottom-3 left-3 rounded border border-[var(--border)] bg-[var(--bg-surface)]/90 px-2 py-1 font-mono text-[10px] text-[var(--text-secondary)]">
            X: {hoverCoord.x.toFixed(2)} · Z: {hoverCoord.z.toFixed(2)} {plan.unitLabel}
          </div>
        )}
      </div>
    </div>
  );
}
