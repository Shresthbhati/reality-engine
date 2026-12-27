import test from "node:test";
import assert from "node:assert/strict";
import { blockPaint, entityDisplay } from "../../src/lib/viewport/entity-display.ts";

test("an entity draws its mesh, a neutral block, or nothing", () => {
  const box = { type: "furniture", hasMesh: false, coveredByShell: false };
  assert.equal(entityDisplay({ ...box, hasMesh: true }, "realistic", false), "mesh");
  assert.equal(entityDisplay(box, "realistic", false), "bounds"); // solid neutral block, no outline
  assert.equal(entityDisplay({ ...box, type: "room" }, "realistic", false), "hidden");
  assert.equal(entityDisplay({ ...box, type: "room" }, "realistic", true), "bounds");
  assert.equal(entityDisplay({ ...box, coveredByShell: true }, "realistic", false), "hidden");
});

test("over a point cloud Real hides unknown-shape blocks, and no two of the four styles paint alike", () => {
  const e = { cloudShown: true, photoShape: false, selected: false };
  const painted = (["realistic", "clay", "xray", "wireframe"] as const).map((m) => blockPaint(m, e));
  assert.deepEqual(painted, ["none", "solid", "tint", "edges"]);
  assert.equal(blockPaint("realistic", { ...e, selected: true }), "edges");
  assert.equal(blockPaint("realistic", { ...e, cloudShown: false }), "solid"); // nothing else to look at
  assert.equal(blockPaint("realistic", { ...e, photoShape: true }), "solid");
});
