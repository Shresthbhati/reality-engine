// VW02: Surface materials — pure, no WebGL.
import assert from "node:assert/strict";
import { surfaceParams, type SurfaceHypothesis } from "../../src/lib/viewport/surface-materials.ts";

assert.deepEqual(surfaceParams("wall"), {
  roughness: 0.9,
  metalness: 0,
  basis: "display_default",
});
assert.deepEqual(surfaceParams("floor"), { roughness: 0.6, metalness: 0, basis: "display_default" });
assert.deepEqual(surfaceParams("window_glass"), {
  roughness: 0.05,
  metalness: 0,
  basis: "display_default",
});
assert.deepEqual(surfaceParams("window_frame"), {
  roughness: 0.5,
  metalness: 0,
  basis: "display_default",
});
assert.deepEqual(surfaceParams("ceiling"), {
  roughness: 0.95,
  metalness: 0,
  basis: "display_default",
});

const h: SurfaceHypothesis = { roughness: 0.3, metallic: 0 };
assert.equal(surfaceParams("floor", h).basis, "hypothesis");
assert.deepEqual(surfaceParams("floor", h), {
  roughness: 0.3,
  metalness: 0,
  basis: "hypothesis",
});

// Values outside 0-1 are ignored (fall back to default).
assert.deepEqual(surfaceParams("wall", { roughness: 1.5 }), {
  roughness: 0.9,
  metalness: 0,
  basis: "display_default",
});
assert.deepEqual(surfaceParams("wall", { roughness: -0.2 }), {
  roughness: 0.9,
  metalness: 0,
  basis: "display_default",
});
assert.deepEqual(surfaceParams("wall", { metallic: NaN }), {
  roughness: 0.9,
  metalness: 0,
  basis: "display_default",
});

// Partial hypothesis: only the provided field wins.
assert.deepEqual(surfaceParams("wall", { roughness: 0.4 }), {
  roughness: 0.4,
  metalness: 0,
  basis: "hypothesis",
});
