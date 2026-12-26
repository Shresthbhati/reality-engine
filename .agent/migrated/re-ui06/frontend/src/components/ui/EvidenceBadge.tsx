import type { CSSProperties } from "react";
import { evidenceState } from "@/lib/evidence/evidence-state";

export interface EvidenceBadgeProps {
  provenance: string | null | undefined;
  hasConflict?: boolean;
  className?: string;
  "data-testid"?: string;
}

const BORDER_STYLE_BY_PATTERN = {
  solid: "solid",
  dashed: "dashed",
  dotted: "dotted",
  hatched: "solid",
} as const;

/**
 * Single evidence badge used across the scene tree, Inspector header, and measurement rows.
 * Always renders visible label text and pattern styling so colour is never the only sign.
 */
export default function EvidenceBadge({
  provenance,
  hasConflict,
  className = "",
  "data-testid": testId,
}: EvidenceBadgeProps) {
  const state = evidenceState(provenance, hasConflict);
  const colorVar = `var(${state.token})`;
  const borderStyle = BORDER_STYLE_BY_PATTERN[state.pattern];

  const style: CSSProperties = {
    color: colorVar,
    borderColor: colorVar,
    borderStyle,
    borderWidth: "1px",
    backgroundImage:
      state.pattern === "hatched"
        ? `repeating-linear-gradient(-45deg, transparent 0 4px, color-mix(in srgb, ${colorVar} 14%, transparent) 4px 6px)`
        : undefined,
    backgroundColor: `color-mix(in srgb, ${colorVar} 10%, transparent)`,
  };

  return (
    <span
      data-testid={testId ?? `evidence-badge-${state.id.toLowerCase()}`}
      data-evidence-state={state.id}
      title={state.hint}
      aria-label={`${state.label}. ${state.hint}`}
      className={`inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium leading-none whitespace-nowrap ${className}`}
      style={style}
    >
      {state.id === "CONFLICT" && (
        <span aria-hidden="true" className="leading-none">
          ⚠
        </span>
      )}
      <span>{state.label}</span>
    </span>
  );
}
