import { test } from "node:test";
import assert from "node:assert/strict";
import { validateRoomPolygon } from "../../src/lib/studio/polygon-validation.ts";

test("validateRoomPolygon accepts valid concave L-shaped room and computes exact area", () => {
  const lShape = [
    { x: 0, z: 0 },
    { x: 6, z: 0 },
    { x: 6, z: 2 },
    { x: 2, z: 2 },
    { x: 2, z: 5 },
    { x: 0, z: 5 },
  ];
  const res = validateRoomPolygon(lShape);
  assert.equal(res.valid, true);
  assert.equal(res.area, 18);
  assert.deepEqual(res.errors, []);
});

test("validateRoomPolygon rejects self-intersecting bowtie, collinear, and <3 vertex polygons", () => {
  const bowtie = [
    { x: 0, z: 0 },
    { x: 4, z: 4 },
    { x: 4, z: 0 },
    { x: 0, z: 4 },
  ];
  const badBowtie = validateRoomPolygon(bowtie);
  assert.equal(badBowtie.valid, false);
  assert.ok(badBowtie.errors.some((e) => e.includes("self-intersects")));

  const tooFew = validateRoomPolygon([{ x: 0, z: 0 }, { x: 1, z: 0 }]);
  assert.equal(tooFew.valid, false);

  const collinear = validateRoomPolygon([{ x: 0, z: 0 }, { x: 2, z: 0 }, { x: 4, z: 0 }]);
  assert.equal(collinear.valid, false);
});
