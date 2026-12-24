import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

/**
 * The Studio's zones (36_UI_SPEC §3): top bar, tree on the left (280), viewport, Inspector on the right (340),
 * then whatever sits below. It only arranges; the parts are passed in.
 */
export default function StudioLayout({
  top,
  left,
  main,
  mainHidden = false,
  right,
  pane,
  overlay,
  over,
  children,
}: {
  top: ReactNode;
  left: ReactNode;
  main: ReactNode;
  mainHidden?: boolean;
  right: ReactNode;
  /** phones: the one pane shown instead of the viewport */
  pane?: ReactNode;
  /** narrow windows: a side zone slid over the viewport */
  overlay?: { side: "left" | "right"; label: string; node: ReactNode; onClose: () => void } | null;
  /** anything else drawn over the middle row */
  over?: ReactNode;
  /** below the middle row */
  children?: ReactNode;
}) {
  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-[var(--bg-base)] text-[var(--text-primary)] select-none">
      {top}
      <div className="relative grid min-h-0 flex-1 grid-cols-[auto_minmax(0,1fr)_auto] grid-rows-[minmax(0,1fr)] overflow-hidden">
        {left && <aside aria-label="Scene" className="z-20 col-start-1 h-full min-h-0 w-[280px] border-r border-[var(--border)]">{left}</aside>}
        {pane && <div className="col-span-3 col-start-1 row-start-1 h-full min-h-0 w-full">{pane}</div>}
        <main className={cn("relative col-start-2 h-full min-h-0 min-w-0 overflow-hidden bg-[var(--bg-base)]", mainHidden && "hidden")}>{main}</main>
        {right && <aside aria-label="Inspector" className="z-20 col-start-3 h-full min-h-0 w-[340px] border-l border-[var(--border)]">{right}</aside>}
        {overlay && (
          <>
            <button type="button" aria-label="Close panel" onClick={overlay.onClose} className="absolute inset-0 z-30 cursor-default bg-[var(--bg-base)]/70" />
            <aside
              aria-label={overlay.label}
              className={cn(
                "absolute inset-y-0 z-40 w-[320px] max-w-[85%] border-[var(--border)] bg-[var(--bg-base)]",
                overlay.side === "left" ? "left-0 border-r" : "right-0 border-l",
              )}
            >
              {overlay.node}
            </aside>
          </>
        )}
        {over}
      </div>
      {children}
    </div>
  );
}
