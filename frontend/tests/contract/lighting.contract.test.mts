import { test } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { installLightingExtended, type LightingData } from "../../src/lib/viewport/lighting.ts";

// Minimal fake renderer: no WebGL context needed.
function makeRenderer() {
  return {
    shadowMap: { type: null, enabled: true },
    toneMapping: null,
    toneMappingExposure: 1,
  } as unknown as THREE.WebGLRenderer;
}

function makeScene() {
  return new THREE.Scene();
}

test("applies preset defaults when no lighting data", () => {
  const renderer = makeRenderer();
  const scene = makeScene();
  const lights = installLightingExtended(renderer, scene, { useEnvironment: false });
  lights.apply("studio", new THREE.Box3(new THREE.Vector3(-5, -5, -5), new THREE.Vector3(5, 5, 5)));
  const ambient = scene.children.find((c) => c instanceof THREE.AmbientLight) as THREE.AmbientLight;
  const key = scene.children.find((c) => c instanceof THREE.DirectionalLight) as THREE.DirectionalLight;
  assert.equal(ambient.intensity, 0);
  assert.equal(key.intensity, 2);
  lights.dispose();
});

test("applies real captured lighting: ambient + directional", () => {
  const renderer = makeRenderer();
  const scene = makeScene();
  const lights = installLightingExtended(renderer, scene, { useEnvironment: false });
  const lighting: LightingData = {
    ambient_irradiance_rgb: [0.2, 0.3, 0.4],
    dominant_light_direction: [1, 0, 0],
    directional_intensity_rgb: [0.8, 0.6, 0.4],
  };
  lights.apply("studio", new THREE.Box3(new THREE.Vector3(-5, -5, -5), new THREE.Vector3(5, 5, 5)), lighting, "estimated");
  const ambient = scene.children.find((c) => c instanceof THREE.AmbientLight) as THREE.AmbientLight;
  const key = scene.children.find((c) => c instanceof THREE.DirectionalLight) as THREE.DirectionalLight;
  assert.equal(ambient.intensity, 0.3);
  assert.equal(key.intensity, 0.6);
  // key color comes from directional intensity (sRGB→linear converted, so red > green > blue)
  assert.ok(key.color.r > key.color.g && key.color.g > key.color.b);
  assert.equal(key.position.x, 10);
  assert.equal(key.position.y, 0);
  assert.equal(key.position.z, 0);
  lights.dispose();
});

test("relighting edits scale ambient and key intensity", () => {
  const renderer = makeRenderer();
  const scene = makeScene();
  const lights = installLightingExtended(renderer, scene, { useEnvironment: false });
  const lighting: LightingData = {
    ambient_irradiance_rgb: [0.2, 0.3, 0.4],
    dominant_light_direction: [0, 1, 0],
    directional_intensity_rgb: [0.8, 0.6, 0.4],
  };
  lights.apply("studio", new THREE.Box3(new THREE.Vector3(-5, -5, -5), new THREE.Vector3(5, 5, 5)), lighting, "estimated");
  const key = scene.children.find((c) => c instanceof THREE.DirectionalLight) as THREE.DirectionalLight;
  assert.equal(key.intensity, 0.6);

  lights.setRelighting({ ambient_scale: 0.5, key_scale: 0.5 });
  lights.apply("studio", new THREE.Box3(new THREE.Vector3(-5, -5, -5), new THREE.Vector3(5, 5, 5)), lighting, "relighting");
  assert.equal(key.intensity, 0.3);
  assert.ok(lights.relightingActive());

  lights.resetRelighting();
  lights.apply("studio", new THREE.Box3(new THREE.Vector3(-5, -5, -5), new THREE.Vector3(5, 5, 5)), lighting, "estimated");
  assert.equal(key.intensity, 0.6);
  assert.ok(!lights.relightingActive());
  lights.dispose();
});

test("distinguishes captured vs estimated layer", () => {
  const renderer = makeRenderer();
  const scene = makeScene();
  const lights = installLightingExtended(renderer, scene, { useEnvironment: false });
  const lighting: LightingData = { ambient_irradiance_rgb: [0.5, 0.5, 0.5] };
  lights.apply("studio", new THREE.Box3(), lighting, "captured");
  assert.equal(lights.currentLayer(), "captured");
  lights.dispose();
});
