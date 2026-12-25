/**
 * Studio multi-selection: which ids the viewport and inspector are told are selected together.
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { activeMultiSelection, keepOnSelect } from "../../src/lib/api/multi-selection-model.ts";

test("a multi-selection is active only while the primary entity belongs to it", () => {
  const multi = ["a", "b"];
  assert.equal(activeMultiSelection(multi, "b"), multi);
  assert.deepEqual(activeMultiSelection(multi, "c"), []);
  assert.deepEqual(activeMultiSelection(multi, null), []);
  assert.deepEqual(activeMultiSelection(["a"], "a"), []);
});

test("the inactive result is one stable array, so the viewport does not re-focus on every render", () => {
  assert.equal(activeMultiSelection([], "a"), activeMultiSelection(["x", "y"], "a"));
});

test("selecting a member keeps the set; selecting anything else drops it for good", () => {
  const multi = ["a", "b"];
  assert.equal(keepOnSelect(multi, "a"), multi);
  assert.deepEqual(keepOnSelect(multi, "c"), []);
  assert.deepEqual(keepOnSelect(multi, null), []);
});
