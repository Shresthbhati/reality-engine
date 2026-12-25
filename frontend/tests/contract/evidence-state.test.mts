/**
 * Contract test for UI06: evidence state mapping (docs/blueprint/36_UI_SPEC.md §5).
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { evidenceState } from "../../src/lib/evidence/evidence-state.ts";

const SPEC_ROWS = [
  {
    input: "OBSERVED",
    id: "OBSERVED",
    label: "Observed",
    pattern: "solid",
    token: "--ev-strong",
    hint: "Seen or measured directly in your photos",
  },
  {
    input: "RECONSTRUCTED",
    id: "RECONSTRUCTED",
    label: "Reconstructed",
    pattern: "solid",
    token: "--ev-muted",
    hint: "Computed from several photos",
  },
  {
    input: "ESTIMATED",
    id: "ESTIMATED",
    label: "Estimated",
    pattern: "dashed",
    token: "--ev-strong",
    hint: "Estimated by a model from the photos",
  },
  {
    input: "INFERRED",
    id: "INFERRED",
    label: "Inferred",
    pattern: "dashed",
    token: "--ev-muted",
    hint: "Assumed from context — not seen",
  },
  {
    input: "GENERATED",
    id: "GENERATED",
    label: "Generated",
    pattern: "dotted",
    token: "--ev-accent",
    hint: "Created by you or a tool — not captured",
  },
  {
    input: "UNKNOWN",
    id: "UNKNOWN",
    label: "Unknown",
    pattern: "hatched",
    token: "--ev-neutral",
    hint: "Not enough evidence",
  },
  {
    input: "CONFLICT",
    id: "CONFLICT",
    label: "Conflict",
    pattern: "solid",
    token: "--ev-warn",
    hint: "Sources disagree — needs review",
  },
] as const;

test("every row of 36_UI_SPEC.md §5 maps to exact label, pattern, token and hint", () => {
  for (const row of SPEC_ROWS) {
    const result = evidenceState(row.input);
    assert.deepEqual(result, {
      id: row.id,
      label: row.label,
      pattern: row.pattern,
      token: row.token,
      hint: row.hint,
    });
  }
});

test("lower case and mixed case inputs match their canonical state", () => {
  for (const row of SPEC_ROWS) {
    const lower = evidenceState(row.input.toLowerCase());
    assert.equal(lower.id, row.id);
    assert.equal(lower.label, row.label);
    assert.equal(lower.pattern, row.pattern);
    assert.equal(lower.token, row.token);
    assert.equal(lower.hint, row.hint);

    const mixed = evidenceState(
      row.input.charAt(0).toUpperCase() + row.input.slice(1).toLowerCase(),
    );
    assert.equal(mixed.id, row.id);
  }
});

test("null, undefined, empty string, and unrecognised strings map to UNKNOWN", () => {
  for (const input of [null, undefined, "", "   ", "anything", "MADE_UP_STATE"]) {
    const result = evidenceState(input);
    assert.equal(result.id, "UNKNOWN");
    assert.equal(result.label, "Unknown");
    assert.equal(result.pattern, "hatched");
    assert.equal(result.token, "--ev-neutral");
  }
});

test("hasConflict=true overrides any provenance value to CONFLICT", () => {
  for (const input of ["OBSERVED", "reconstructed", "GENERATED", null, undefined, ""]) {
    const result = evidenceState(input, true);
    assert.equal(result.id, "CONFLICT");
    assert.equal(result.label, "Conflict");
    assert.equal(result.pattern, "solid");
    assert.equal(result.token, "--ev-warn");
    assert.equal(result.hint, "Sources disagree — needs review");
  }
});

test("generated-family values the backend records are Generated, not Unknown", () => {
  for (const input of ["PROCEDURAL", "synthesized", "PRIOR_GENERATED"]) {
    assert.equal(evidenceState(input).id, "GENERATED", input);
  }
});
