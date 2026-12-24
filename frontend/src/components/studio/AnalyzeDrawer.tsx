"use client";

import { useEffect, useRef, type ReactNode } from "react";
import dynamic from "next/dynamic";
import { X } from "lucide-react";
import PreliminaryBadge from "@/components/ui/PreliminaryBadge";
import { cn } from "@/lib/utils";
import { useStudioStore, type DrawerTool } from "@/lib/workspace/studio-store";

/** The specialist tools, each loaded the first time it is opened. */
export const MapPlotView = dynamic(() => import("@/components/map/MapPlotView"), { ssr: false });
export const ConstructionProgressModal = dynamic(() => import("@/components/workspace/ConstructionProgressModal"), { ssr: false });
export const MepTopologyPanel = dynamic(() => import("@/components/studio/MepTopologyPanel").then((m) => m.MepTopologyPanel), { ssr: false });
export const SurfaceQualityPanel = dynamic(() => import("@/components/studio/SurfaceQualityPanel").then((m) => m.SurfaceQualityPanel), { ssr: false });
export const ThermalEnvelopeModal = dynamic(() => import("@/components/studio/ThermalEnvelopeModal").then((m) => m.ThermalEnvelopeModal), { ssr: false });
export const LifeSafetyAccessibilityModal = dynamic(() => import("@/components/studio/LifeSafetyAccessibilityModal").then((m) => m.LifeSafetyAccessibilityModal), { ssr: false });
export const ClashDetectionPanel = dynamic(() => import("@/components/studio/ClashDetectionPanel").then((m) => m.ClashDetectionPanel), { ssr: false });
export const TakeoffScheduleModal = dynamic(() => import("@/components/studio/TakeoffScheduleModal").then((m) => m.TakeoffScheduleModal), { ssr: false });
export const SectionDrawingModal = dynamic(() => import("@/components/studio/SectionDrawingModal").then((m) => m.SectionDrawingModal), { ssr: false });

/** What had focus when the drawer was opened from outside it. */
let opener: HTMLElement | null = null;

function closeDrawer() {
  useStudioStore.getState().dispatch({ type: "closeDrawer" });
  if (opener?.isConnected) opener.focus();
}

/**
 * The one right-hand drawer (36_UI_SPEC §3). It shows while the store's drawer is `tool`; the store holds one
 * value, so there is never a second drawer.
 */
export default function AnalyzeDrawer({
  tool,
  title,
  keepMounted = false,
  switcher,
  children,
}: {
  tool: Exclude<DrawerTool, null>;
  title: string;
  /** keep the tool's state while the drawer is closed */
  keepMounted?: boolean;
  switcher?: ReactNode;
  children: ReactNode;
}) {
  const open = useStudioStore((s) => s.drawer === tool);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const el = document.activeElement;
    if (el instanceof HTMLElement && el !== document.body && !el.closest("[data-analyze-drawer]")) opener = el;
    closeRef.current?.focus();
    // Capture phase: Escape closes the drawer only, not also the selection behind it.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      closeDrawer();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [open]);

  if (!open && !keepMounted) return null;

  return (
    <aside
      data-analyze-drawer
      data-testid={open ? "analyze-drawer" : undefined}
      aria-label={title}
      className={cn(
        "fixed bottom-0 right-0 top-12 z-40 w-[420px] max-w-full flex-col border-l border-border bg-panel text-fg shadow-2xl",
        open ? "flex" : "hidden",
      )}
    >
      <header className="flex h-10 shrink-0 items-center justify-between border-b border-border px-3">
        <h2 className="text-sm font-semibold">
          {title}
          <PreliminaryBadge />
        </h2>
        <button ref={closeRef} type="button" onClick={closeDrawer} aria-label={`Close ${title}`} className="cursor-pointer rounded p-1 text-fg-muted hover:text-fg">
          <X className="h-4 w-4" />
        </button>
      </header>
      {switcher}
      <div className="min-h-0 flex-1 overflow-auto">{children}</div>
    </aside>
  );
}
