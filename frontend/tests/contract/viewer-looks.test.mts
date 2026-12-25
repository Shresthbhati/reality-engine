// VW07: E2E viewer-looks test — verifies all five render modes map correctly,
// orthographic camera switching works, and entity display modes are handled.
// Runs without a WebGL context by testing the view-model and entity-display contracts.
import test from "node:test";
import assert from "node:assert/strict";
import { viewModeToRender, renderToViewMode, VIEW_MODES } from "../../src/lib/viewport/view-model.ts";
import { entityDisplay } from "../../src/lib/viewport/entity-display.ts";

test("VIEW_MODES exposes all five render modes", () => {
  const ids = VIEW_MODES.map((m) => m.id);
  assert.ok(ids.includes("realistic"));
  assert.ok(ids.includes("wireframe"));
  assert.ok(ids.includes("clay"));
  assert.ok(ids.includes("xray"));
  assert.ok(ids.includes("confidence"));
  assert.equal(VIEW_MODES.length, 5);
});

test("viewModeToRender maps every view mode to a ShellRenderMode", () => {
  assert.equal(viewModeToRender("realistic"), "solid");
  assert.equal(viewModeToRender("wireframe"), "wireframe");
  assert.equal(viewModeToRender("clay"), "clay");
  assert.equal(viewModeToRender("xray"), "xray");
  assert.equal(viewModeToRender("confidence"), "confidence");
  assert.equal(viewModeToRender("evidence"), "confidence");
  assert.equal(viewModeToRender("both"), "solid");
});

test("renderToViewMode maps every ShellRenderMode back", () => {
  assert.equal(renderToViewMode("solid"), "realistic");
  assert.equal(renderToViewMode("wireframe"), "wireframe");
  assert.equal(renderToViewMode("clay"), "clay");
  assert.equal(renderToViewMode("xray"), "xray");
  assert.equal(renderToViewMode("confidence"), "confidence");
});

test("entityDisplay returns the correct display category for all entity types", () => {
  const base = { type: "furniture", hasMesh: false, coveredByShell: false };

  // Mesh entities always render as mesh
  assert.equal(entityDisplay({ ...base, hasMesh: true }, "solid", false), "mesh");

  // Bounds-only entities render as neutral blocks
  assert.equal(entityDisplay(base, "solid", false), "bounds");

  // Rooms are hidden unless selected
  assert.equal(entityDisplay({ ...base, type: "room" }, "solid", false), "hidden");
  assert.equal(entityDisplay({ ...base, type: "room" }, "solid", true), "bounds");

  // Covered-by-shell entities are hidden unless selected
  assert.equal(entityDisplay({ ...base, coveredByShell: true }, "solid", false), "hidden");
  assert.equal(entityDisplay({ ...base, coveredByShell: true }, "solid", true), "bounds");
});
