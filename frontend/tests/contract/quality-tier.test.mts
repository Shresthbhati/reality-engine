// VW06: quality-tier — pure, no WebGL.
import assert from "node:assert/strict";
import { qualityFor, shadowMapSize, pointDecimate, softCorners, type QualityTier } from "../../src/lib/viewport/quality-tier.ts";

const tiers: QualityTier[] = ["low", "medium", "high"];

for (const t of tiers) {
  assert.equal(qualityFor(t), t);
}
assert.equal(qualityFor("garbage"), "medium");
assert.equal(qualityFor(""), "medium");
assert.equal(qualityFor(undefined as unknown as string), "medium");

// Monotonic: low <= medium <= high
assert.ok(shadowMapSize("low") < shadowMapSize("medium") && shadowMapSize("medium") < shadowMapSize("high"));
assert.ok(pointDecimate("low") > pointDecimate("medium") && pointDecimate("medium") > pointDecimate("high"));
assert.equal(softCorners("low"), false);
assert.equal(softCorners("medium"), true);
assert.equal(softCorners("high"), true);

// Specific values
assert.equal(shadowMapSize("low"), 512);
assert.equal(shadowMapSize("medium"), 1024);
assert.equal(shadowMapSize("high"), 2048);
assert.equal(pointDecimate("low"), 8);
assert.equal(pointDecimate("medium"), 4);
assert.equal(pointDecimate("high"), 2);
