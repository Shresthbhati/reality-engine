/**
 * Evidence state resolution (spec 36 §5): every provenance row maps to a
 * state; null / "" / anything resolves to UNKNOWN; case is ignored.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { evidenceState } from "../../src/lib/evidence/evidence-state.ts";

type State = ReturnType<typeof evidenceState>;

const expectState = (
  actual: State,
  { id, label, pattern, token, hint }: { id: string; label: string; pattern: State["pattern"]; token: string; hint: string },
) => {
  assert.strictEqual(actual.id, id);
  assert.strictEqual(actual.label, label);
  assert.strictEqual(actual.pattern, pattern);
  assert.strictEqual(actual.token, token);
  assert.strictEqual(actual.hint, hint);
};

test("OBSERVED → solid Observed, seen in photos", () => {
  expectState(evidenceState("OBSERVED"), {
    id: "observed",
    label: "Observed",
    pattern: "solid",
    token: "--ev-strong",
    hint: "Seen or measured directly in your photos",
  });
});

test("RECONSTRUCTED → solid Reconstructed, computed from several photos", () => {
  expectState(evidenceState("RECONSTRUCTED"), {
    id: "reconstructed",
    label: "Reconstructed",
    pattern: "solid",
    token: "--ev-muted",
    hint: "Computed from several photos",
  });
});

test("ESTIMATED → dashed Estimated, model estimate", () => {
  expectState(evidenceState("ESTIMATED"), {
    id: "estimated",
    label: "Estimated",
    pattern: "dashed",
    token: "--ev-strong",
    hint: "Estimated by a model from the photos",
  });
});

test("INFERRED → dashed Inferred, assumed from context", () => {
  expectState(evidenceState("INFERRED"), {
    id: "inferred",
    label: "Inferred",
    pattern: "dashed",
    token: "--ev-muted",
    hint: "Assumed from context — not seen",
  });
});

test("GENERATED → dotted Generated, created by user or tool", () => {
  expectState(evidenceState("GENERATED"), {
    id: "generated",
    label: "Generated",
    pattern: "dotted",
    token: "--ev-accent",
    hint: "Created by you or a tool — not captured",
  });
});

test("UNKNOWN → hatched Unknown, not enough evidence", () => {
  expectState(evidenceState("UNKNOWN"), {
    id: "unknown",
    label: "Unknown",
    pattern: "hatched",
    token: "--ev-neutral",
    hint: "Not enough evidence",
  });
});

test("null, empty string and unknown strings all resolve to UNKNOWN", () => {
  for (const p of [null, undefined, "", "anything", "not-a-state"]) {
    expectState(evidenceState(p), {
      id: "unknown",
      label: "Unknown",
      pattern: "hatched",
      token: "--ev-neutral",
      hint: "Not enough evidence",
    });
  }
});

test("upper and lower case provenance both work", () => {
  const upper = evidenceState("observed");
  const lower = evidenceState("OBSERVED");
  assert.deepStrictEqual(upper, lower);
});

test("hasConflict wins and returns CONFLICT", () => {
  const conflict = evidenceState("OBSERVED", true);
  expectState(conflict, {
    id: "conflict",
    label: "Conflict",
    pattern: "solid",
    token: "--ev-warn",
    hint: "Sources disagree — needs review",
  });
});
