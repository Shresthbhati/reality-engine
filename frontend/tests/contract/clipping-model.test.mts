import { test } from "node:test";
import assert from "node:assert/strict";
import { clampClippingRatio, computeClippingPlaneParams } from "../../src/lib/viewport/clipping-model.ts";

test("clipping-model computes valid Three.js plane normals and constants from bounds", () => {
  assert.equal(clampClippingRatio(Number.NaN), 0.5);
  assert.equal(clampClippingRatio(-1), 0);
  assert.equal(clampClippingRatio(2), 1);

  assert.equal(computeClippingPlaneParams([0, 0, 0], [10, 4, 8], { axis: null, ratio: 0.5, inverted: false }), null);

  const yHalf = computeClippingPlaneParams([0, 0, 0], [10, 4, 8], { axis: "y", ratio: 0.5, inverted: false });
  assert.deepEqual(yHalf, { normal: [0, -1, 0], constant: 2, position: 2 });

  const yInv = computeClippingPlaneParams([0, 0, 0], [10, 4, 8], { axis: "y", ratio: 0.25, inverted: true });
  assert.deepEqual(yInv, { normal: [0, 1, 0], constant: -1, position: 1 });
});
