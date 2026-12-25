import { test } from "node:test";
import assert from "node:assert/strict";
import {
  focusFromPose, mapFade, panesFor, planFeatures, poseFromFocus, widthForZoom, worldAnchor, zoomForWidth,
} from "../../src/lib/viewport/split-model.ts";

const near = (a: number, b: number, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);
const shown = (...a: Parameters<typeof panesFor>) => Object.entries(panesFor(...a)).filter(([, on]) => on).map(([k]) => k);

test("each layout mounts only its panes; no position means no map", () => {
  assert.deepEqual(shown("3d", true, 0), ["three"]);
  assert.deepEqual(shown("plan", true, 0), ["plan"]);
  assert.deepEqual(shown("split", false, 0), ["three", "plan"]);
  assert.deepEqual(shown("map3d", true, 0), ["map", "three"]);
  assert.deepEqual(shown("map3d", false, 0), ["three", "placeOnMap"]);
  assert.deepEqual(shown("map", false, 0), ["placeOnMap"]);
});

test("the map alone crossfades to 3D below 200 m and back", () => {
  assert.equal(mapFade(5000), 0);
  assert.equal(mapFade(200), 0);
  near(mapFade(150), 0.5);
  assert.equal(mapFade(100), 1);
  assert.deepEqual(shown("map", true, mapFade(500)), ["map"]);
  assert.deepEqual(shown("map", true, mapFade(150)), ["map", "three"]);
  assert.deepEqual(shown("map", true, mapFade(20)), ["three"]);
});

test("the plan lands on the map at true size and rotation, with the selected room marked", () => {
  const items = [{ id: "r1", kind: "room", polygon: [[0, 0], [10, 0], [10, 5]] as [number, number][] }];
  const [f] = planFeatures(items, { lat: 0, lon: 0, rotation_deg: 90 }, "r1").features;
  assert.deepEqual(f.properties, { id: "r1", kind: "room", selected: true });
  const ring = f.geometry.coordinates[0];
  assert.equal(ring.length, 4); // closed
  // turned a quarter clockwise, the 10 m wall that ran east now runs south
  near(ring[1][0], 0, 1e-9);
  near(ring[1][1] * 111_195.08, -10, 1e-3);
  assert.equal(planFeatures(items, { lat: 0, lon: 0, rotation_deg: 0 }, null).features[0].properties.selected, false);
});

test("a world's anchor comes from its site placement, else its own position, else nothing", () => {
  const site = {
    anchor: { lat: 0, lon: 0, rotation_deg: 0 },
    placements: [{ world_id: "w", center_m: { x: 100, z: 0 }, rotation_deg: 0 }],
  };
  const placed = worldAnchor(site, "w", { x: 10, z: 0 }, null)!;
  near(placed.lon * 111_195.08, 90, 1e-3); // the world's footprint centre sits on the placement centre
  assert.deepEqual(worldAnchor(null, "w", { x: 0, z: 0 }, { lat: 1, lng: 2 }), { lat: 1, lon: 2, rotation_deg: 0 });
  assert.equal(worldAnchor({ anchor: null, placements: [] }, "w", { x: 0, z: 0 }, { lat: null, lng: null }), null);
});

test("3D camera and map zoom say the same view", () => {
  const pose = { position: [3, 8, 6] as [number, number, number], target: [0, 1, 0] as [number, number, number] };
  const f = { x: 4, z: -2, widthM: 30, bearingDeg: 90 };
  const moved = poseFromFocus(f, pose, 1.6);
  const back = focusFromPose(moved, 1.6);
  near(back.x, 4); near(back.z, -2); near(back.widthM, 30); near(back.bearingDeg, 90);
  assert.ok(moved.position[1] > moved.target[1], "keeps looking down");
  near(widthForZoom(zoomForWidth(150, 28.6, 800), 28.6, 800), 150);
});
