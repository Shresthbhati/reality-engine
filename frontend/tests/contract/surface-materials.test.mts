import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { surfaceMaterial, surfaceParams } from "../../src/lib/viewport/surface-materials.ts";

test("surfaceParams returns the display default for each kind", () => {
  assert.deepEqual(surfaceParams("wall"), { roughness: 0.9, metalness: 0, basis: "display_default" });
  for (const [kind, roughness] of [
    ["floor", 0.6], ["window_glass", 0.05], ["window_frame", 0.5], ["ceiling", 0.95],
    ["false_ceiling", 0.95], ["ceiling_step", 0.95], ["furniture", 0.9],
  ] as const) {
    assert.deepEqual(surfaceParams(kind), { roughness, metalness: 0, basis: "display_default" }, kind);
  }
});

test("a hypothesis inside 0-1 is used and labelled", () => {
  assert.deepEqual(surfaceParams("floor", { roughness: 0.3, metallic: 0 }), { roughness: 0.3, metalness: 0, basis: "hypothesis" });
  assert.deepEqual(surfaceParams("wall", { metallic: 1 }), { roughness: 0.9, metalness: 1, basis: "hypothesis" });
});

test("a value outside 0-1, NaN or not a number is ignored", () => {
  for (const bad of [-0.1, 1.1, NaN, Infinity, "0.3", null, {}]) {
    const h = { roughness: bad, metallic: bad } as unknown as { roughness?: number; metallic?: number };
    assert.deepEqual(surfaceParams("floor", h), { roughness: 0.6, metalness: 0, basis: "display_default" }, String(bad));
  }
});

test("studio materials are physically based; glass is a cheap transparent physical material", () => {
  const wall = surfaceMaterial("wall", { color: 0xb45a3c }, false);
  assert.ok(wall instanceof THREE.MeshStandardMaterial);
  assert.equal(wall.roughness, 0.9);
  assert.equal(wall.metalness, 0);
  assert.equal(wall.color.getHex(), 0xb45a3c);

  const glass = surfaceMaterial("window_glass", { opacity: 0.35, transparent: true }, false);
  assert.ok(glass instanceof THREE.MeshPhysicalMaterial);
  assert.equal(glass.transmission, 0);
  assert.equal(glass.opacity, 0.25);
  assert.equal(glass.transparent, true);
});

test("evidence mode is unlit with the exact colour and the same pass-through parameters", () => {
  const map = new THREE.Texture();
  const mat = surfaceMaterial("window_glass", { color: 0x10b981, opacity: 0.35, transparent: true, alphaTest: 0.02, map }, true);
  assert.equal(mat.type, "MeshBasicMaterial");
  assert.equal(mat.color.getHex(), 0x10b981);
  assert.equal(mat.opacity, 0.35);
  assert.equal(mat.alphaTest, 0.02);
  assert.equal((mat as THREE.MeshBasicMaterial).map, map);
});

// the "not measured" stripe overlay is injected at these chunks: without them it silently disappears
test("every material type used for the shell has the shader chunks the stripe overlay replaces", () => {
  for (const lib of [THREE.ShaderLib.standard, THREE.ShaderLib.physical, THREE.ShaderLib.basic]) {
    assert.ok(lib.vertexShader.includes("#include <common>"));
    assert.ok(lib.vertexShader.includes("#include <begin_vertex>"));
    assert.ok(lib.fragmentShader.includes("#include <common>"));
    assert.ok(lib.fragmentShader.includes("#include <dithering_fragment>"));
  }
});
