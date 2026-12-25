// VW01: Studio lighting presets and presetFor — pure, no WebGL.
import assert from "node:assert/strict";
import { LIGHTING, presetFor, type LightingPreset } from "../../src/lib/viewport/lighting.ts";

assert.deepEqual(LIGHTING.studio, {
  toneMapping: "neutral",
  exposure: 1,
  environment: 0.6,
  ambient: 0,
  key: 2,
  shadows: true,
});

assert.deepEqual(LIGHTING.flat, {
  toneMapping: "none",
  exposure: 1,
  environment: 0,
  ambient: 3,
  key: 0,
  shadows: false,
});

assert.equal(presetFor("confidence"), "flat");
assert.equal(presetFor("solid"), "studio");
assert.equal(presetFor("wireframe"), "studio");
assert.equal(presetFor("both"), "studio");
