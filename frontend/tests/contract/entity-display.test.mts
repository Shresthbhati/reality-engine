import test from "node:test";
import assert from "node:assert/strict";
import { entityDisplay } from "../../src/lib/viewport/entity-display.ts";

test("an entity draws its mesh, a neutral block, or nothing", () => {
  const box = { type: "furniture", hasMesh: false, coveredByShell: false };
  assert.equal(entityDisplay({ ...box, hasMesh: true }, "realistic", false), "mesh");
  assert.equal(entityDisplay(box, "realistic", false), "bounds"); // solid neutral block, no outline
  assert.equal(entityDisplay({ ...box, type: "room" }, "realistic", false), "hidden");
  assert.equal(entityDisplay({ ...box, type: "room" }, "realistic", true), "bounds");
  assert.equal(entityDisplay({ ...box, coveredByShell: true }, "realistic", false), "hidden");
});
