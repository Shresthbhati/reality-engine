import test from "node:test";
import assert from "node:assert/strict";
import { nextTier } from "../../src/lib/viewport/quality-tier.ts";

test("nextTier steps down when slow, up when fast, else holds", () => {
  assert.equal(nextTier(2, 40), 1);
  assert.equal(nextTier(1, 40), 0);
  assert.equal(nextTier(0, 40), 0);
  assert.equal(nextTier(1, 10), 2);
  assert.equal(nextTier(2, 20), 2); // 14-33 ms: nothing changes
});
