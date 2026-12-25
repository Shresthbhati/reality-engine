"use client";

import { cn } from "@/lib/utils";
import type { EvidenceState } from "@/lib/evidence/evidence-state";

/**
 * One evidence badge. The label text always shows; colour is never the only
 * sign — the border pattern (solid / dashed / dotted / hatched) carries the
 * meaning too, and CONFLICT adds a warning mark.
 */
export interface EvidenceBadgeProps {
  state: EvidenceState;
  hasConflict?: boolean;
  className?: string;
}

export function EvidenceBadge({ state, hasConflict = false, className }: EvidenceBadgeProps) {
  const st = hasConflict
    ? { ...state, id: "conflict", label: "Conflict", pattern: "solid", token: "--ev-warn", hint: "Sources disagree — needs review" }
    : state;

  const hatch =
    st.pattern === "hatched"
      ? `repeating-linear-gradient(45deg, ${`var(${st.token})`}, ${`var(${st.token})`} 2px, transparent 2px, transparent 4px)`
      : undefined;

  return (
    <span
      data-testid="evidence-badge"
      aria-label={st.hint}
      title={st.hint}
      className={cn(
        "inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[10px] font-semibold leading-none",
        className,
      )}
      style={{
        borderStyle: st.pattern === "hatched" ? "dotted" : st.pattern,
        borderColor: `var(${st.token})`,
        color: `var(${st.token})`,
        background: hatch,
      }}
    >
      {st.id === "conflict" && <span aria-hidden="true" className="shrink-0">⚠</span>}
      {st.label}
    </span>
  );
}
