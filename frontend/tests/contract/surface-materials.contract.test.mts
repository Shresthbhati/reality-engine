import { test } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { surfaceMaterial, surfaceParams, type RealSurfaceMaterial, waterColorFromMaterial } from "../../src/lib/viewport/surface-materials.ts";

test("surfaceParams uses the kind default and labels it display_default when nothing is measured", () => {
  const p = surfaceParams("wall");
  assert.equal(p.basis, "display_default");
  assert.equal(p.roughness, 0.9);
  assert.equal(p.metalness, 0);
});

test("surfaceParams treats measured roughness/metallic as a hypothesis", () => {
  const p = surfaceParams("wall", { roughness: 0.4, metallic: 0.8 });
  assert.equal(p.basis, "hypothesis");
  assert.equal(p.roughness, 0.4);
  assert.equal(p.metalness, 0.8);
});

test("surfaceMaterial applies observed color_rgb as albedo and never infers roughness/metallic from class_name", () => {
  const mat = surfaceMaterial("wall", { color: 0xffffff }, false, {
    color_rgb: [1, 0, 0],
    class_name: "steel",
  } as RealSurfaceMaterial);
  assert.ok(mat instanceof THREE.MeshStandardMaterial);
  // pure sRGB red converts to linear red
  assert.match(String(mat.color.r), /^1(\.0+)?$/);
  assert.equal(mat.color.g, 0);
  assert.equal(mat.color.b, 0);
  // "steel" class_name must NOT change roughness/metalness: still the wall display default
  assert.equal(mat.roughness, 0.9);
  assert.equal(mat.metalness, 0);
});

test("surfaceMaterial applies measured roughness/metallic when supplied", () => {
  const mat = surfaceMaterial("wall", { color: 0xffffff }, false, {
    roughness: 0.25,
    metallic: 0.6,
  } as RealSurfaceMaterial);
  assert.equal(mat.roughness, 0.25);
  assert.equal(mat.metalness, 0.6);
});

test("surfaceMaterial evidence path returns an unlit material ignoring colour", () => {
  const mat = surfaceMaterial("wall", { color: 0xff0000 }, true, { color_rgb: [0, 1, 0] } as RealSurfaceMaterial);
  assert.ok(mat instanceof THREE.MeshBasicMaterial);
});

test("waterColorFromMaterial uses observed color_rgb as captured appearance", () => {
  assert.equal(waterColorFromMaterial({ color_rgb: [0.1, 0.5, 0.8] }), new THREE.Color().setRGB(0.1, 0.5, 0.8, THREE.SRGBColorSpace).getHex());
});

test("waterColorFromMaterial returns default when material is missing", () => {
  assert.equal(waterColorFromMaterial(undefined), 0x4a90c2);
  assert.equal(waterColorFromMaterial(null), 0x4a90c2);
  assert.equal(waterColorFromMaterial({}), 0x4a90c2);
});

test("waterColorFromMaterial returns default when color_rgb is invalid", () => {
  assert.equal(waterColorFromMaterial({ color_rgb: [1, 2, 3] }), 0x4a90c2); // out of range
  assert.equal(waterColorFromMaterial({ color_rgb: [0.5] }), 0x4a90c2); // wrong length
});

