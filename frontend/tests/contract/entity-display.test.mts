// VW04: entity-display — pure, no WebGL.
import assert from "node:assert/strict";
import { entityDisplay } from "../../src/lib/viewport/entity-display.ts";

const box = { type: "furniture", hasMesh: false, coveredByShell: false };

assert.equal(entityDisplay({ ...box, hasMesh: true }, "solid", false), "mesh");
assert.equal(entityDisplay(box, "solid", false), "bounds");
assert.equal(entityDisplay({ ...box, type: "room" }, "solid", false), "hidden");
assert.equal(entityDisplay({ ...box, type: "room" }, "solid", true), "bounds");
assert.equal(entityDisplay({ ...box, coveredByShell: true }, "solid", false), "hidden");
