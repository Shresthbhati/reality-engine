/**
 * W1 water layer for the WorldIR 3D viewport.
 *
 * Water bodies are detected from WorldIR entities of type ``water``. Each one renders as a static
 * surface plane built from its PLANE geometry bounds (bounds_min/bounds_max) with the observed
 * captured colour, plus a shoreline boundary outline. Nothing is inferred: the colour comes only
 * from ``Material.color_rgb`` via ``waterColorFromMaterial``, which falls back to a default when
 * the colour was never observed.
 *
 * No WebGL state is assumed beyond the passed-in root group, so this is directly testable in Node.
 */

import * as THREE from "three";
import type { WorldIR } from "@/types/worldir";
import { waterColorFromMaterial } from "./surface-materials";

export interface WaterLayerOptions {
  world: WorldIR;
  root: THREE.Group;
  waterVisible: boolean;
}

/** Build static surface planes (and shoreline boundaries) for every water entity in `world`. */
export function buildWaterLayer(options: WaterLayerOptions): THREE.Group | null {
  const { world, root, waterVisible } = options;
  const entities = world.entities || {};
  const geometries = world.geometries || {};
  const materials = world.materials as Record<string, unknown> | undefined;

  const waterEntities = Object.values(entities).filter((e) => e.type.toLowerCase() === "water");
  if (waterEntities.length === 0) return null;

  const group = new THREE.Group();
  group.visible = waterVisible;

  for (const e of waterEntities) {
    const geomId = (e.geometry_ids || [])[0];
    const g = geometries[geomId];
    if (!g || !g.bounds_min || !g.bounds_max) continue;

    const mn = [g.bounds_min.x, g.bounds_min.y, g.bounds_min.z];
    const mx = [g.bounds_max.x, g.bounds_max.y, g.bounds_max.z];
    const sizeX = Math.max(0.1, mx[0] - mn[0]);
    const sizeY = Math.max(0.1, mx[1] - mn[1]);
    const sizeZ = Math.max(0.1, mx[2] - mn[2]);
    if (!sizeX || !sizeY || !sizeZ) continue;

    // Dominant plane orientation: smallest dimension is the normal
    const dims = [sizeX, sizeY, sizeZ];
    const normalAxis = dims.indexOf(Math.min(...dims));

    let geometry: THREE.PlaneGeometry;
    const position = new THREE.Vector3((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2);
    const rotation = new THREE.Euler();

    if (normalAxis === 1) {
      geometry = new THREE.PlaneGeometry(sizeX, sizeZ);
      rotation.set(-Math.PI / 2, 0, 0);
    } else if (normalAxis === 0) {
      geometry = new THREE.PlaneGeometry(sizeY, sizeZ);
      rotation.set(0, -Math.PI / 2, 0);
    } else {
      geometry = new THREE.PlaneGeometry(sizeX, sizeY);
    }

    // Observed water colour from captured appearance (Material.color_rgb). Never inferred.
    const matId = (e.material_ids || [])[0];
    const color = waterColorFromMaterial(materials?.[matId]);

    const waterMat = new THREE.MeshPhysicalMaterial({
      color,
      transparent: true,
      opacity: 0.65,
      transmission: 0.3,
      roughness: 0.1,
      metalness: 0.0,
      depthWrite: true,
    });

    const mesh = new THREE.Mesh(geometry, waterMat);
    mesh.position.copy(position);
    mesh.rotation.copy(rotation);
    mesh.userData = { entityId: e.id, entityType: "water" };

    // Shoreline boundary
    const shoreline = new THREE.LineLoop(
      new THREE.EdgesGeometry(geometry),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.45 })
    );
    shoreline.rotation.copy(rotation);
    mesh.add(shoreline);

    group.add(mesh);
  }

  root.add(group);
  return group;
}
