/**
 * Evidence language — one mapping used by the tree, the inspector header,
 * measurement rows and exports (spec 36 §5). Pattern and label carry the
 * meaning; colour only reinforces it, never stands alone.
 */

export type EvidencePattern = "solid" | "dashed" | "dotted" | "hatched";

export interface EvidenceState {
  id: string;
  label: string;
  pattern: EvidencePattern;
  token: string;
  hint: string;
}

const CONFLICT: EvidenceState = {
  id: "conflict",
  label: "Conflict",
  pattern: "solid",
  token: "--ev-warn",
  hint: "Sources disagree — needs review",
};

const UNKNOWN: EvidenceState = {
  id: "unknown",
  label: "Unknown",
  pattern: "hatched",
  token: "--ev-neutral",
  hint: "Not enough evidence",
};

const STATES: Record<string, EvidenceState> = {
  OBSERVED: {
    id: "observed",
    label: "Observed",
    pattern: "solid",
    token: "--ev-strong",
    hint: "Seen or measured directly in your photos",
  },
  RECONSTRUCTED: {
    id: "reconstructed",
    label: "Reconstructed",
    pattern: "solid",
    token: "--ev-muted",
    hint: "Computed from several photos",
  },
  ESTIMATED: {
    id: "estimated",
    label: "Estimated",
    pattern: "dashed",
    token: "--ev-strong",
    hint: "Estimated by a model from the photos",
  },
  INFERRED: {
    id: "inferred",
    label: "Inferred",
    pattern: "dashed",
    token: "--ev-muted",
    hint: "Assumed from context — not seen",
  },
  GENERATED: {
    id: "generated",
    label: "Generated",
    pattern: "dotted",
    token: "--ev-accent",
    hint: "Created by you or a tool — not captured",
  },
  UNKNOWN: {
    id: "unknown",
    label: "Unknown",
    pattern: "hatched",
    token: "--ev-neutral",
    hint: "Not enough evidence",
  },
};

/**
 * Resolve one evidence state from a provenance value. Unknown provenance
 * (null, "", any unlisted string) resolves to UNKNOWN, never a guess.
 * When sources disagree (hasConflict) the CONFLICT state wins.
 */
export function evidenceState(
  provenance: string | null | undefined,
  hasConflict?: boolean,
): EvidenceState {
  if (hasConflict) return CONFLICT;
  const key = provenance == null ? null : String(provenance).toUpperCase();
  if (!key) return UNKNOWN;
  const found = STATES[key];
  return found ?? UNKNOWN;
}
