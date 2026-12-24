import type { CSSProperties } from "react";
import { evidenceState } from "@/lib/evidence/evidence-state";

export interface EvidenceBadgeProps {
  provenance: string | null | undefined;
  hasConflict?: boolean;
  className?: string;
  "data-testid"?: string;
  /** Narrower wording than the state's own (a tape-verified dimension is Observed, but says Verified). */
  label?: string;
  hint?: string;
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
  label,
  hint,
}: EvidenceBadgeProps) {
  const state = evidenceState(provenance, hasConflict);
  const text = label ?? state.label;
  // an unrecognised value is still shown on hover, not dropped
  const help = hint ?? (state.id === "UNKNOWN" && provenance ? `${state.hint} (recorded as "${provenance}")` : state.hint);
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
  };

  return (
    <span
      data-testid={testId ?? `evidence-badge-${state.id.toLowerCase()}`}
      data-evidence-state={state.id}
      title={help}
      aria-label={`${text}. ${help}`}
      className={`inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium leading-none whitespace-nowrap ${className}`}
      style={style}
    >
      {state.id === "CONFLICT" && (
        <span aria-hidden="true" className="leading-none">
          ⚠
        </span>
      )}
      <span>{text}</span>
    </span>
  );
}
