import test from "node:test";
import assert from "node:assert/strict";
import {
  LIGHTING,
  presetFor,
  shadowFlags,
} from "../../src/lib/viewport/lighting.ts";

test("LIGHTING specs match studio and flat presets", () => {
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
});

test("presetFor maps confidence to flat and all other modes to studio", () => {
  assert.equal(presetFor("confidence"), "flat");
  assert.equal(presetFor("solid"), "studio");
  assert.equal(presetFor("wireframe"), "studio");
  assert.equal(presetFor("both"), "studio");
});

test("walls, floors, furniture and structural solids cast and receive", () => {
  for (const kind of ["wall", "floor", "furniture", "column", "beam", "stairs", "stair"]) {
    assert.deepEqual(shadowFlags(kind), { castShadow: true, receiveShadow: true }, kind);
  }
});

test("ceilings, glass, room volumes and anything unclassified only receive", () => {
  for (const kind of ["ceiling", "window", "window_glass", "door", "opening", "room", "corridor", "space", "building", "reconstructed_mesh", "unknown"]) {
    assert.deepEqual(shadowFlags(kind), { castShadow: false, receiveShadow: true }, kind);
  }
});
