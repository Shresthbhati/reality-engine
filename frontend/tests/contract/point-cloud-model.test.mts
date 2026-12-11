import { test } from "node:test";
import assert from "node:assert/strict";
import { clampPointSize, computePointCloudColors, DEFAULT_POINT_SIZE } from "../../src/lib/viewport/point-cloud-model.ts";

test("point-cloud-model clamps sizes and computes height/distance color buffers", () => {
  assert.equal(clampPointSize(Number.NaN), DEFAULT_POINT_SIZE);
  assert.equal(clampPointSize(0.001), 0.015);
  assert.equal(clampPointSize(1.0), 0.15);

  const pts = new Float32Array([0, 0, 0, 0, 5, 0]);
  const heightCols = computePointCloudColors(pts, "height");
  assert.equal(heightCols.length, 6);
  // Higher point should have warmer (higher R, lower B) than lower point
  assert.ok(heightCols[3] > heightCols[0]);
  assert.ok(heightCols[5] < heightCols[2]);

  const distCols = computePointCloudColors(pts, "distance", [0, 0, 0]);
  assert.equal(distCols.length, 6);
  assert.ok(distCols[3] > distCols[0]);
});
