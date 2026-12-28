/**
 * Studio and flat lighting presets for the WorldIR 3D viewport.
 *
 * Constants and `presetFor` stay free of WebGL/DOM calls so Node contract
 * tests can verify them directly.
 *
 * Real captured / estimated lighting from ``world.environment.lighting`` is
 * applied on top of the presets: ``ambient_irradiance_rgb`` drives the ambient
 * light, ``dominant_light_direction`` + ``directional_intensity_rgb`` drive the
 * key directional light, and ``sh_coefficients`` (spherical harmonics) are
 * available for image-based lighting in a later step.  User relighting edits
 * are kept client-side only (never written to WorldIR) so the original captured
 * lighting remains distinguishable from the edited rendering.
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

/** Real lighting estimate as stored in WorldIR.environment["lighting"]. */
export interface LightingData {
  sh_coefficients?: number[][];
  ambient_irradiance_rgb?: [number, number, number];
  dominant_light_direction?: [number, number, number];
  directional_intensity_rgb?: [number, number, number];
  diagnostics?: Record<string, unknown>;
}

/** Which lighting layer is currently driving the key/ambient lights. */
export type LightingLayer = "captured" | "estimated" | "relighting";

const CASTING_KINDS = new Set(["wall", "floor", "furniture", "column", "beam", "stairs", "stair"]);

/** Shadow role of a surface. Allow-list: a ceiling, glass, a room volume or an unclassified mesh must not shade the inside. */
export function shadowFlags(kind: string): { castShadow: boolean; receiveShadow: boolean } {
  return { castShadow: CASTING_KINDS.has(kind), receiveShadow: true };
}

const KEY_DIRECTION = new THREE.Vector3(6, 14, 5).normalize();
const WORLD_UP = new THREE.Vector3(0, 1, 0);
const FALLBACK_HALF_EXTENT = 10;

/** Default relighting edits applied on top of estimated lighting when the user enables relighting. */
const DEFAULT_RELIGHTING: Record<string, unknown> = {
  ambient_scale: 1.0,
  key_scale: 1.0,
  direction_override: null as [number, number, number] | null,
};

export function installLighting(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
): {
  apply(p: LightingPreset, bounds: THREE.Box3): void;
  dispose(): void;
} {
  return installLightingExtended(renderer, scene);
}

/** Extended lighting installation that can apply real captured / estimated / relighting data. */
export function installLightingExtended(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  { useEnvironment = true }: { useEnvironment?: boolean } = {},
): {
  apply(
    preset: LightingPreset,
    bounds: THREE.Box3,
    lighting?: LightingData | null,
    layer?: LightingLayer,
  ): void;
  dispose(): void;
  setRelighting(edits: Record<string, unknown>): void;
  resetRelighting(): void;
  relightingActive(): boolean;
  currentLayer(): LightingLayer | null;
  getCurrentSpec(): LightingSpec;
} {
  let pmrem: THREE.PMREMGenerator | null = null;
  let envTarget: { texture: THREE.Texture; dispose(): void } | null = null;
  if (useEnvironment) {
    pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    envTarget = pmrem.fromScene(roomEnv, 0.04);
    roomEnv.dispose();
    scene.environment = envTarget.texture;
  }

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
      corner.set(i & 1 ? maxX : minX, i & 2 ? maxY : minY, i & 4 ? maxZ : minZ);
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

  //: client-side relighting edits (never persisted to WorldIR)
  let relightingEdits: Record<string, unknown> = { ...DEFAULT_RELIGHTING };
  let relightingOn = false;
  let currentLayer: LightingLayer | null = null;
  let hasData = false;

  function clamp01(v: unknown): number {
    const n = typeof v === "number" && Number.isFinite(v) ? v : NaN;
    return Number.isNaN(n) ? 1 : Math.max(0, Math.min(1, n));
  }

  function applySpec(spec: LightingSpec, bounds: THREE.Box3) {
    renderer.toneMapping = spec.toneMapping === "neutral" ? THREE.NeutralToneMapping : THREE.NoToneMapping;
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
  }

  /**
   * Apply a preset, optionally overlaid with real lighting data.
   *
   * - ``captured``: use ambient_irradiance_rgb + dominant_light_direction from the
   *   WorldIR ``lighting`` record (photos as captured).
   * - ``estimated``: same fields from the lighting estimate (default when data present).
   * - ``relighting``: apply client-side relighting edits on top of estimated lighting.
   *
   * When no lighting data is available the preset defaults apply unchanged.
   */
  function apply(
    preset: LightingPreset,
    bounds: THREE.Box3,
    lighting?: LightingData | null,
    layer: LightingLayer = "estimated",
  ) {
    const spec = { ...LIGHTING[preset] };
    currentLayer = layer;

    const hasLighting = Boolean(lighting && Object.keys(lighting).length > 0);

    if (hasLighting && lighting) {
      const amb = lighting.ambient_irradiance_rgb;
      const dir = lighting.dominant_light_direction;
      const inten = lighting.directional_intensity_rgb;

      // Real ambient irradiance (captured / estimated) overrides preset ambient.
      if (amb) {
        spec.ambient = Math.max(0, Math.min(3, (amb[0] + amb[1] + amb[2]) / 3));
        ambientLight.color = new THREE.Color().setRGB(amb[0], amb[1], amb[2], THREE.SRGBColorSpace);
      } else {
        ambientLight.color.setHex(0xffffff);
      }

      // Real dominant direction + intensity overrides preset key light.
      if (dir) {
        keyLight.visible = true;
        keyLight.castShadow = true;
      }

      if (inten) {
        spec.key = Math.max(0, Math.min(5, (inten[0] + inten[1] + inten[2]) / 3));
        keyLight.color = new THREE.Color().setRGB(inten[0], inten[1], inten[2], THREE.SRGBColorSpace);
      } else {
        keyLight.color.setHex(0xffffff);
      }

      // Relighting edits applied client-side on top of estimated lighting.
      if (relightingOn) {
        const aScale = clamp01(relightingEdits.ambient_scale);
        const kScale = clamp01(relightingEdits.key_scale);
        spec.ambient *= aScale;
        spec.key *= kScale;
        ambientLight.intensity = spec.ambient;
        keyLight.intensity = spec.key;
      }
    }

    applySpec(spec, bounds);
    scene.environmentIntensity = spec.environment;

    // Override key-light position/direction from real lighting data after the
    // shadow camera has been sized (fitShadowCamera would otherwise overwrite it).
    // Relighting direction_override (user edit) takes precedence over captured/estimated.
    let dir: [number, number, number] | null = null;
    if (lighting && lighting.dominant_light_direction) {
      dir = lighting.dominant_light_direction;
    }
    if (relightingOn) {
      const dOverride = relightingEdits.direction_override;
      if (Array.isArray(dOverride) && dOverride.length === 3 && dOverride.every((v) => typeof v === "number")) {
        dir = dOverride as [number, number, number];
      }
    }
    if (dir) {
      keyLight.position.set(dir[0], dir[1], dir[2]).normalize();
      keyLight.position.multiplyScalar(10);
      keyLight.target.position.set(0, 0, 0);
      keyLight.target.updateMatrixWorld(true);
      keyLight.updateMatrixWorld(true);
    }
  }

  function setRelighting(edits: Record<string, unknown>) {
    relightingEdits = { ...DEFAULT_RELIGHTING, ...edits };
    relightingOn = true;
    currentLayer = "relighting";
  }

  function resetRelighting() {
    relightingEdits = { ...DEFAULT_RELIGHTING };
    relightingOn = false;
    currentLayer = hasData ? "estimated" : null;
  }

  return {
    apply(preset, bounds, lighting?, layer = "estimated") {
      hasData = Boolean(lighting && Object.keys(lighting ?? {}).length > 0);
      apply(preset, bounds, lighting, layer);
    },
    dispose() {
      scene.remove(ambientLight);
      scene.remove(keyLight);
      scene.remove(keyLight.target);
      keyLight.shadow.map?.dispose();
      keyLight.shadow.dispose();
      keyLight.dispose();
      ambientLight.dispose();
      if (envTarget && scene.environment === envTarget.texture) {
        scene.environment = null;
        envTarget.dispose();
      }
      if (pmrem) pmrem.dispose();
    },
    setRelighting,
    resetRelighting,
    relightingActive: () => relightingOn,
    currentLayer: () => currentLayer,
    getCurrentSpec: () => ({ ...LIGHTING.studio }),
  };
}
