/**
 * Studio and flat lighting presets for the WorldIR 3D viewport.
 *
 * Constants and `presetFor` stay free of WebGL/DOM calls so Node contract
 * tests can verify them directly.
 */

import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { ShellRenderMode } from "./room-shell-model.ts";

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

const CASTING_KINDS = new Set(["wall", "floor", "furniture", "column", "beam", "stairs", "stair"]);

/** Shadow role of a surface. Allow-list: a ceiling, glass, a room volume or an unclassified mesh must not shade the inside. */
export function shadowFlags(kind: string): { castShadow: boolean; receiveShadow: boolean } {
  return { castShadow: CASTING_KINDS.has(kind), receiveShadow: true };
}

const KEY_DIRECTION = new THREE.Vector3(6, 14, 5).normalize();
const WORLD_UP = new THREE.Vector3(0, 1, 0);
const FALLBACK_HALF_EXTENT = 10;

export function installLighting(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
): { apply(p: LightingPreset, bounds: THREE.Box3): void; dispose(): void } {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const roomEnv = new RoomEnvironment();
  const envTarget = pmrem.fromScene(roomEnv, 0.04);
  roomEnv.dispose();
  scene.environment = envTarget.texture;

  const ambientLight = new THREE.AmbientLight(0xffffff, LIGHTING.studio.ambient);
  scene.add(ambientLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, LIGHTING.studio.key);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.normalBias = 0.02;
  scene.add(keyLight);
  scene.add(keyLight.target);

  renderer.shadowMap.type = THREE.PCFShadowMap;

  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  const corner = new THREE.Vector3();
  const lightView = new THREE.Matrix4();
  const lightViewInv = new THREE.Matrix4();

  function fitShadowCamera(bounds: THREE.Box3) {
    const empty = bounds.isEmpty();
    if (empty) {
      center.set(0, 0, 0);
      size.set(FALLBACK_HALF_EXTENT * 2, FALLBACK_HALF_EXTENT * 2, FALLBACK_HALF_EXTENT * 2);
    } else {
      bounds.getCenter(center);
      bounds.getSize(size);
    }

    const extent = Math.max(size.x, size.y, size.z, 1);
    const distance = Math.max(extent * 1.5, 10);

    keyLight.target.position.copy(center);
    keyLight.position.copy(center).addScaledVector(KEY_DIRECTION, distance);
    keyLight.target.updateMatrixWorld(true);
    keyLight.updateMatrixWorld(true);

    lightView.lookAt(keyLight.position, center, WORLD_UP);
    lightView.setPosition(keyLight.position);
    lightViewInv.copy(lightView).invert();

    const minX = empty ? -FALLBACK_HALF_EXTENT : bounds.min.x;
    const minY = empty ? -FALLBACK_HALF_EXTENT : bounds.min.y;
    const minZ = empty ? -FALLBACK_HALF_EXTENT : bounds.min.z;
    const maxX = empty ? FALLBACK_HALF_EXTENT : bounds.max.x;
    const maxY = empty ? FALLBACK_HALF_EXTENT : bounds.max.y;
    const maxZ = empty ? FALLBACK_HALF_EXTENT : bounds.max.z;

    let lxMin = Infinity;
    let lxMax = -Infinity;
    let lyMin = Infinity;
    let lyMax = -Infinity;
    let lzMin = Infinity;
    let lzMax = -Infinity;

    for (let i = 0; i < 8; i++) {
      corner.set(
        i & 1 ? maxX : minX,
        i & 2 ? maxY : minY,
        i & 4 ? maxZ : minZ,
      );
      corner.applyMatrix4(lightViewInv);
      if (corner.x < lxMin) lxMin = corner.x;
      if (corner.x > lxMax) lxMax = corner.x;
      if (corner.y < lyMin) lyMin = corner.y;
      if (corner.y > lyMax) lyMax = corner.y;
      if (corner.z < lzMin) lzMin = corner.z;
      if (corner.z > lzMax) lzMax = corner.z;
    }

    const padX = Math.max(0.5, (lxMax - lxMin) * 0.05);
    const padY = Math.max(0.5, (lyMax - lyMin) * 0.05);
    const padZ = Math.max(0.5, (lzMax - lzMin) * 0.05);

    const cam = keyLight.shadow.camera;
    cam.left = lxMin - padX;
    cam.right = lxMax + padX;
    cam.top = lyMax + padY;
    cam.bottom = lyMin - padY;
    cam.near = Math.max(0.1, -lzMax - padZ);
    cam.far = Math.max(cam.near + 1, -lzMin + padZ);
    cam.updateProjectionMatrix();
  }

  return {
    apply(preset: LightingPreset, bounds: THREE.Box3) {
      const spec = LIGHTING[preset];
      renderer.toneMapping =
        spec.toneMapping === "neutral" ? THREE.NeutralToneMapping : THREE.NoToneMapping;
      renderer.toneMappingExposure = spec.exposure;
      renderer.shadowMap.enabled = spec.shadows;

      scene.environmentIntensity = spec.environment;
      ambientLight.intensity = spec.ambient;
      keyLight.intensity = spec.key;
      keyLight.castShadow = spec.shadows;
      keyLight.visible = spec.key > 0;

      if (spec.shadows) {
        fitShadowCamera(bounds);
      }
    },
    dispose() {
      scene.remove(ambientLight);
      scene.remove(keyLight);
      scene.remove(keyLight.target);
      keyLight.shadow.map?.dispose();
      keyLight.shadow.dispose();
      keyLight.dispose();
      ambientLight.dispose();
      if (scene.environment === envTarget.texture) {
        scene.environment = null;
      }
      envTarget.dispose();
      pmrem.dispose();
    },
  };
}
