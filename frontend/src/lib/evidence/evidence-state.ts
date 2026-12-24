/**
 * Canonical evidence state mapping for Reality Studio (docs/blueprint/36_UI_SPEC.md §5).
 *
 * Pattern and label always carry the meaning; colour only reinforces it.
 * Unknown or unrecognised values never fall back to a guessed positive state.
 */

export type EvidencePattern = "solid" | "dashed" | "dotted" | "hatched";

export type EvidenceStateId =
  | "OBSERVED"
  | "RECONSTRUCTED"
  | "ESTIMATED"
  | "INFERRED"
  | "GENERATED"
  | "UNKNOWN"
  | "CONFLICT";

export type EvidenceToken =
  | "--ev-strong"
  | "--ev-muted"
  | "--ev-accent"
  | "--ev-neutral"
  | "--ev-warn";

export interface EvidenceStateInfo {
  id: EvidenceStateId;
  label: string;
  pattern: EvidencePattern;
  token: EvidenceToken;
  hint: string;
}

const EVIDENCE_STATES: Record<EvidenceStateId, EvidenceStateInfo> = {
  OBSERVED: {
    id: "OBSERVED",
    label: "Observed",
    pattern: "solid",
    token: "--ev-strong",
    hint: "Seen or measured directly in your photos",
  },
  RECONSTRUCTED: {
    id: "RECONSTRUCTED",
    label: "Reconstructed",
    pattern: "solid",
    token: "--ev-muted",
    hint: "Computed from several photos",
  },
  ESTIMATED: {
    id: "ESTIMATED",
    label: "Estimated",
    pattern: "dashed",
    token: "--ev-strong",
    hint: "Estimated by a model from the photos",
  },
  INFERRED: {
    id: "INFERRED",
    label: "Inferred",
    pattern: "dashed",
    token: "--ev-muted",
    hint: "Assumed from context — not seen",
  },
  GENERATED: {
    id: "GENERATED",
    label: "Generated",
    pattern: "dotted",
    token: "--ev-accent",
    hint: "Created by you or a tool — not captured",
  },
  UNKNOWN: {
    id: "UNKNOWN",
    label: "Unknown",
    pattern: "hatched",
    token: "--ev-neutral",
    hint: "Not enough evidence",
  },
  CONFLICT: {
    id: "CONFLICT",
    label: "Conflict",
    pattern: "solid",
    token: "--ev-warn",
    hint: "Sources disagree — needs review",
  },
};

/** Other names the backend records for content that was not captured. */
const ALIASES: Record<string, EvidenceStateId> = { PROCEDURAL: "GENERATED", SYNTHESIZED: "GENERATED", PRIOR_GENERATED: "GENERATED" };

export function evidenceState(
  provenance: string | null | undefined,
  hasConflict?: boolean,
): EvidenceStateInfo {
  if (hasConflict) return EVIDENCE_STATES.CONFLICT;
  if (typeof provenance !== "string") return EVIDENCE_STATES.UNKNOWN;
  const raw = provenance.trim().toUpperCase();
  const key = ALIASES[raw] ?? raw;
  if (Object.hasOwn(EVIDENCE_STATES, key)) {
    return EVIDENCE_STATES[key as EvidenceStateId];
  }
  return EVIDENCE_STATES.UNKNOWN;
}
