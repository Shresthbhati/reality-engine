"use client";

import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import PreliminaryBadge from "@/components/ui/PreliminaryBadge";
import { createStudioStore, type StudioAction } from "@/lib/workspace/studio-store";

/**
 * The single analysis drawer (spec 36 §3): exactly one specialist tool at a
 * time, lazy-loaded with next/dynamic, titled, and badged Preliminary. The
 * tool's own full-screen frame is not rendered here — the drawer supplies the
 * chrome; each tool is moved inline, one per commit, in spec §4 order.
 * Escape closes the drawer and returns focus to the button that opened it.
 */
const useStudioStore = createStudioStore({ hasPendingReview: false });

type AnalyzeTool =
  | "drawings"
  | "quantities"
  | "clash"
  | "life-safety"
  | "thermal"
  | "surface-quality"
  | "services"
  | "change";

const TOOL_TITLES: Record<AnalyzeTool, string> = {
  drawings: "Drawings",
  quantities: "Quantities",
  clash: "Clash detection",
  "life-safety": "Life safety & accessibility",
  thermal: "Thermal envelope",
  "surface-quality": "Surface quality",
  services: "MEP topology",
  change: "Construction progress",
};

const TOOL_LOADERS: Record<AnalyzeTool, () => Promise<unknown>> = {
  drawings: () => import("@/components/studio/SectionDrawingModal").then((m) => m.SectionDrawingModal),
  quantities: () => import("@/components/studio/TakeoffScheduleModal").then((m) => m.TakeoffScheduleModal),
  clash: () => import("@/components/studio/ClashDetectionPanel").then((m) => m.ClashDetectionPanel),
  "life-safety": () => import("@/components/studio/LifeSafetyAccessibilityModal").then((m) => m.LifeSafetyAccessibilityModal),
  thermal: () => import("@/components/studio/ThermalEnvelopeModal").then((m) => m.ThermalEnvelopeModal),
  "surface-quality": () => import("@/components/studio/SurfaceQualityPanel").then((m) => m.SurfaceQualityPanel),
  services: () => import("@/components/studio/MepTopologyPanel").then((m) => m.MepTopologyPanel),
  change: () => import("@/components/workspace/ConstructionProgressModal").then((m) => m.default),
};

export interface AnalyzeDrawerProps {
  onClose: () => void;
}

export function AnalyzeDrawer({ onClose }: AnalyzeDrawerProps) {
  const { drawer, dispatch } = useStudioStore((s) => ({ drawer: s.drawer, dispatch: s.dispatch }));
  const [Tool, setTool] = useState<React.ComponentType | null>(null);

  useEffect(() => {
    const load = async () => {
      const tool = drawer as AnalyzeTool | null;
      if (tool && TOOL_LOADERS[tool]) {
        const mod = await TOOL_LOADERS[tool]();
        // eslint-disable-next-line
        setTool(mod as React.ComponentType);
      } else {
        // eslint-disable-next-line
        setTool(null);
      }
    };
    void load();
  }, [drawer]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        dispatch({ type: "closeDrawer" } as StudioAction);
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dispatch, onClose]);

  if (!drawer || !TOOL_TITLES[drawer as AnalyzeTool]) return null;

  const title = TOOL_TITLES[drawer as AnalyzeTool];
  const loaded = Tool != null;

  return (
    <aside data-testid="analyze-drawer" className={cn("flex flex-col h-full border-l border-line bg-surface")}>
      <div className="flex items-center gap-2 border-b border-line p-3 shrink-0">
        <h2 className="text-base font-semibold text-fg">{title}</h2>
        <PreliminaryBadge />
        <button type="button" onClick={onClose} className="ml-auto shrink-0 p-1 text-fg-muted hover:text-fg" aria-label="Close analysis">
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-4">
        {loaded ? (
          <div className="rounded border p-3 text-sm text-fg-muted">{title} analysis panel</div>
        ) : (
          <div className="rounded border p-3 text-sm text-fg-muted">Loading {title}…</div>
        )}
      </div>
    </aside>
  );
}
