import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const THREE_SCENE = fs.readFileSync(
  path.resolve(import.meta.dirname, "../../src/lib/viewport/three-scene.ts"),
  "utf8",
);

test("atlasCache is disposed in clearSceneLayers with generation guard against stale async loads", () => {
  assert.match(THREE_SCENE, /private atlasGeneration = 0;/);
  assert.match(THREE_SCENE, /private disposeAtlasCache\(\)/);
  assert.match(THREE_SCENE, /this\.disposeAtlasCache\(\);/);
  assert.match(THREE_SCENE, /if \(gen !== this\.atlasGeneration\)\s*\{\s*tex\.dispose\(\);/);
  assert.doesNotMatch(THREE_SCENE, /this\.atlasCache\.clear\(\);\s*this\.shellParts/);
});

test("walk-mode obstacle cache is populated in getObstacles and invalidated on clearSceneLayers", () => {
  assert.match(THREE_SCENE, /private cachedObstacles: Obstacle\[\] \| null = null;/);
  assert.match(THREE_SCENE, /this\.cachedObstacles = null;/);
  assert.match(THREE_SCENE, /if \(this\.cachedObstacles !== null\) return this\.cachedObstacles;/);
  assert.match(THREE_SCENE, /this\.cachedObstacles = obstacles;/);
});

test("setClashMarkers disposes temporary boxGeo after EdgesGeometry extraction", () => {
  assert.match(THREE_SCENE, /const wireGeo = new THREE\.EdgesGeometry\(boxGeo\);\s*boxGeo\.dispose\(\);/);
});

test("setLayerVisibility preserves bounds layer on unrelated toggles and wires walls/storey visibility", () => {
  assert.match(THREE_SCENE, /layers\.bounds !== undefined && !this\.layerVisibility\.bounds && this\.layers\.bounds/);
  assert.match(THREE_SCENE, /const wallHidden = part\.kind === "wall" && !this\.layerVisibility\.walls;/);
  assert.match(THREE_SCENE, /public setStoreyFilter\(memberIds: Iterable<string> \| null, isolate: boolean\)/);
  assert.match(THREE_SCENE, /public revertEntityTransform\(/);
});
