"use client";

import { cn } from "@/lib/utils";

/**
 * Studio layout: four fixed zones plus one drawer (spec 36 §3).
 *
 * Top 48px, left 280px, right 340px, viewport fills the rest. Bottom timeline
 * is 40px closed / 220px open. Drawer is 420px wide over the Inspector. Below
 * 1100px the left zone becomes an overlay; below 768px the app serves the
 * mobile route (handled by the router, not here).
 */
export interface StudioLayoutProps {
  top: React.ReactNode;
  left: React.ReactNode;
  viewport: React.ReactNode;
  right: React.ReactNode;
  drawer: React.ReactNode | null;
  timeline: React.ReactNode | null;
  timelineOpen: boolean;
  className?: string;
}

export function StudioLayout({
  top,
  left,
  viewport,
  right,
  drawer,
  timeline,
  timelineOpen,
  className,
}: StudioLayoutProps) {
  return (
    <div className={cn("flex flex-col h-full", className)}>
      <div className="z-20 shrink-0 border-b border-line bg-elevated" style={{ height: 48 }}>
        {top}
      </div>
      <div className="flex-1 overflow-hidden relative">
        <aside className="z-10 w-[280px] shrink-0 border-r border-line bg-surface overflow-y-auto md:static">
          {left}
        </aside>
        <div className="flex-1 overflow-hidden">{viewport}</div>
        <aside className="z-10 w-[340px] shrink-0 border-l border-line bg-surface overflow-y-auto">
          {right}
        </aside>
      </div>
      {timelineOpen && timeline && (
        <div className="z-30 shrink-0 border-t border-line bg-surface overflow-y-auto" style={{ height: timelineOpen ? 220 : 40 }}>
          {timeline}
        </div>
      )}
      {drawer && (
        <aside className="fixed z-40 inset-y-0 right-0 w-[420px] bg-surface border-l border-line overflow-y-auto md:static">
          {drawer}
        </aside>
      )}
    </div>
  );
}
