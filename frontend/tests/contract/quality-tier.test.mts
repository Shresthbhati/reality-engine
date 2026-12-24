import test from "node:test";
import assert from "node:assert/strict";
import { nextTier, settleTier } from "../../src/lib/viewport/quality-tier.ts";

test("nextTier steps down when slow, up when fast, else holds", () => {
  assert.equal(nextTier(2, 40), 1);
  assert.equal(nextTier(1, 40), 0);
  assert.equal(nextTier(0, 40), 0);
  assert.equal(nextTier(1, 10), 2);
  assert.equal(nextTier(2, 20), 2); // 14-33 ms: nothing changes
});

test("a tier lost to one slow spell comes back once fast frames hold", () => {
  let s = settleTier({ tier: 2, fast: 0 }, 40);
  assert.equal(s.tier, 1);
  for (let i = 0; i < 3; i++) s = settleTier(s, 9);
  assert.equal(s.tier, 2);
});

test("alternating fast and slow measurements never climb", () => {
  let s = settleTier({ tier: 2, fast: 0 }, 40);
  const seen: number[] = [];
  for (const ms of [9, 40, 9, 40, 9, 40]) seen.push((s = settleTier(s, ms)).tier);
  assert.deepEqual(seen, [1, 0, 0, 0, 0, 0]);
});
