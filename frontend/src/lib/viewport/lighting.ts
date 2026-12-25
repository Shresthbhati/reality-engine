/** VW01: Studio lighting presets and installation for the Three.js viewport.
 *
 * Colours must stay honest: NeutralToneMapping keeps base colours, and Evidence
 * ("confidence") mode uses flat lighting so measured colours are exact.
 */

import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { shadowMapSize } from "./quality-tier.ts";
import type { QualityTier } from "./quality-tier";
import type { ShellRenderMode } from "./room-shell-model";

export type LightingPreset = "studio" | "flat";

export interface LightingSpec {
  toneMapping: "neutral" | "none";
  exposure: number;
  environment: number;
  ambient: number;
  key: number;
  shadows: boolean;
}

export const LIGHTING: Record<LightingPreset, LightingSpec> = {
  studio: {
    toneMapping: "neutral",
    exposure: 1,
    environment: 0.6,
    ambient: 0,
    key: 2,
    shadows: true,
  },
  flat: {
    toneMapping: "none",
    exposure: 1,
    environment: 0,
    ambient: 3,
    key: 0,
    shadows: false,
  },
};

export function presetFor(mode: ShellRenderMode): LightingPreset {
  return mode === "confidence" ? "flat" : "studio";
}

let pmrem: THREE.PMREMGenerator | null = null;
let envTexture: THREE.Texture | null = null;
let keyLight: THREE.DirectionalLight | null = null;

export function installLighting(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  qualityTier: QualityTier = "medium",
): { apply(p: LightingPreset, bounds: THREE.Box3): void; dispose(): void } {
  pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const ambient = new THREE.AmbientLight(0xffffff, 0);
  scene.add(ambient);

  keyLight = new THREE.DirectionalLight(0xffffff, 1);
  keyLight.castShadow = true;
  const shadow = keyLight.shadow as THREE.DirectionalLightShadow;
  shadow.mapSize.width = shadowMapSize(qualityTier);
  shadow.mapSize.height = shadowMapSize(qualityTier);
  shadow.normalBias = 0.02;
  scene.add(keyLight);

  let current: LightingPreset = "studio";

  function apply(p: LightingPreset, bounds: THREE.Box3): void {
    current = p;
    const spec = LIGHTING[p];

    renderer.toneMapping =
      spec.toneMapping === "neutral" ? (THREE as any).ReinhardToneMapping : THREE.NoToneMapping;
    (renderer as any).exposure = spec.exposure;

    if (spec.environment > 0) {
      envTexture = pmrem!.fromScene(new RoomEnvironment()).texture;
      scene.environment = envTexture;
      scene.environmentIntensity = spec.environment;
    } else {
      scene.environment = null;
      scene.environmentIntensity = 0;
    }

    // Ambient: studio = 0 (environment + key light carry it), flat = spec.ambient
    (ambient as THREE.AmbientLight).intensity = spec.ambient;

    // Key light
    keyLight!.intensity = spec.key;
    keyLight!.castShadow = spec.shadows;

    if (spec.shadows && !bounds.isEmpty()) {
      const size = new THREE.Vector3();
      bounds.getSize(size);
      const extent = Math.max(size.x, size.y, size.z) * 1.1;
      const cam = keyLight!.shadow.camera as THREE.OrthographicCamera;
      cam.left = -extent / 2;
      cam.right = extent / 2;
      cam.top = extent / 2;
      cam.bottom = -extent / 2;
      cam.near = 0.1;
      cam.far = extent * 3;
      cam.updateProjectionMatrix();
      const center = bounds.getCenter(new THREE.Vector3());
      keyLight!.position.copy(center).add(
        new THREE.Vector3(1, 1.5, 1).normalize().multiplyScalar(extent),
      );
      keyLight!.lookAt(center);
    }
  }

  function dispose(): void {
    if (envTexture) {
      envTexture.dispose();
      envTexture = null;
    }
    if (pmrem) {
      pmrem.dispose();
      pmrem = null;
    }
    if (keyLight) {
      keyLight.shadow.map?.dispose();
      scene.remove(keyLight);
      keyLight = null;
    }
    scene.remove(ambient);
  }

  return { apply, dispose };
}
