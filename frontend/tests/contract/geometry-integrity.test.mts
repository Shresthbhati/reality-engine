import { test } from "node:test";
import assert from "node:assert/strict";
import { validateMeshIntegrity, validatePointCloudIntegrity, validateWorldGeometries } from "../../src/lib/viewport/geometry-integrity.ts";

test("validatePointCloudIntegrity rejects NaN coordinates and empty buffers", () => {
  assert.equal(validatePointCloudIntegrity(null).valid, true);
  assert.equal(validatePointCloudIntegrity(new Float32Array([])).valid, false);
  const bad = validatePointCloudIntegrity(new Float32Array([0, 1, Number.NaN]));
  assert.equal(bad.valid, false);
  assert.equal(bad.invalidCoordinateCount, 1);
  assert.equal(validatePointCloudIntegrity(new Float32Array([0, 1, 2])).valid, true);
});

test("validateMeshIntegrity detects out-of-range indices, NaN vertices, and missing normals", () => {
  const badIdx = validateMeshIntegrity({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 9]),
    normals: null,
  } as never);
  assert.equal(badIdx.valid, false);
  assert.equal(badIdx.outOfRangeIndexCount, 1);
  assert.equal(badIdx.warnings.length, 1);

  const ok = validateMeshIntegrity({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
  } as never);
  assert.equal(ok.valid, true);
  assert.equal(ok.warnings.length, 0);
});

test("validateMeshIntegrity flags degenerate triangles and validateWorldGeometries catches inverted bounds and unit mismatch", () => {
  const deg = validateMeshIntegrity({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 0, 1]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
  });
  assert.equal(deg.valid, true);
  assert.match(deg.warnings[0] ?? "", /degenerate/);

  const wg = validateWorldGeometries({
    g1: { bounds_min: { x: 5, y: 0, z: 0 }, bounds_max: { x: 1, y: 1, z: 1 }, length_units: "meter", is_physically_metric: false },
  });
  assert.equal(wg.errors.length, 2);
});
