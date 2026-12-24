import { test } from "node:test";
import assert from "node:assert/strict";
import { buildFloorPlan } from "../../src/lib/studio/floor-plan-model.ts";

test("buildFloorPlan derives 2D plan only from entities with real bounding geometry and respects scale units", () => {
  const empty = buildFloorPlan({ id: "w", entities: { r1: { id: "r1", type: "room" } } });
  assert.equal(empty.items.length, 0);
  assert.equal(empty.bounds, null);

  const plan = buildFloorPlan({
    id: "w",
    metadata: { scale: { state: "relative" } },
    entities: {
      s1: { id: "s1", type: "storey", name: "Ground" },
      s2: { id: "s2", type: "storey", name: "Upper" },
      r1: { id: "r1", type: "room", name: "Room A", parent_id: "s1", geometry_ids: ["g1"], confidence: 0.9 },
      w1: { id: "w1", type: "wall", name: "Wall 1", parent_id: "r1", geometry_ids: ["g2"], confidence: 0.3 },
      r2: { id: "r2", type: "room", name: "Room B", parent_id: "s2", geometry_ids: ["g3"] },
    },
    geometries: {
      g1: { id: "g1", type: "bbox", bounds_min: { x: 0, y: 0, z: 0 }, bounds_max: { x: 4, y: 3, z: 5 } },
      g2: { id: "g2", type: "bbox", bounds_min: { x: 0, y: 0, z: 0 }, bounds_max: { x: 4, y: 3, z: 0.2 } },
      g3: { id: "g3", type: "bbox", bounds_min: { x: 0, y: 3, z: 0 }, bounds_max: { x: 4, y: 6, z: 5 } },
    },
  });

  assert.equal(plan.items.length, 3);
  assert.equal(plan.storeys.length, 2);
  assert.equal(plan.isMetric, false);
  assert.equal(plan.unitLabel, "units");
  assert.equal(plan.items.find((i) => i.id === "w1")?.uncertain, true);

  const filtered = buildFloorPlan(
    {
      id: "w",
      entities: {
        s1: { id: "s1", type: "storey", name: "Ground" },
        s2: { id: "s2", type: "storey", name: "Upper" },
        r1: { id: "r1", type: "room", name: "Room A", parent_id: "s1", geometry_ids: ["g1"] },
        r2: { id: "r2", type: "room", name: "Room B", parent_id: "s2", geometry_ids: ["g3"] },
      },
      geometries: {
        g1: { id: "g1", type: "bbox", bounds_min: { x: 0, y: 0, z: 0 }, bounds_max: { x: 4, y: 3, z: 5 } },
        g3: { id: "g3", type: "bbox", bounds_min: { x: 0, y: 3, z: 0 }, bounds_max: { x: 4, y: 6, z: 5 } },
      },
    },
    "s1",
  );
  assert.deepEqual(filtered.items.map((i) => i.id), ["r1"]);
});

test("buildFloorPlan preserves concave footprint_polygon_xyz_m, marks AABB fallback, and counts unknown footprints", () => {
  const lShape = [
    [0, 0, 0],
    [6, 0, 0],
    [6, 0, 2],
    [2, 0, 2],
    [2, 0, 5],
    [0, 0, 5],
  ];
  const plan = buildFloorPlan({
    id: "w",
    coordinate_frame: "metric_enu",
    entities: {
      s2: { id: "s2", type: "storey", name: "Upper", custom_properties: { elevation_m: 3.5 } },
      s1: { id: "s1", type: "storey", name: "Ground", custom_properties: { elevation_m: 0.0 } },
      r1: { id: "r1", type: "room", name: "L-Room", parent_id: "s1", custom_properties: { footprint_polygon_xyz_m: lShape } },
      w1: { id: "w1", type: "wall", name: "Box Wall", parent_id: "r1", geometry_ids: ["g1"] },
      wMissing: { id: "wMissing", type: "wall", name: "Ghost Wall", parent_id: "r1", geometry_ids: [] },
    },
    geometries: {
      g1: { id: "g1", type: "bbox", bounds_min: { x: 0, y: 0, z: 0 }, bounds_max: { x: 6, y: 3, z: 0.2 } },
    },
  });

  assert.equal(plan.coordinateFrame, "metric_enu");
  assert.deepEqual(plan.storeys.map((s) => s.id), ["s1", "s2"]);
  assert.equal(plan.unknownFootprintCount, 1);

  const roomItem = plan.items.find((i) => i.id === "r1");
  assert.equal(roomItem?.isBoundingBoxOnly, false);
  assert.equal(roomItem?.polygon.length, 6);

  const wallItem = plan.items.find((i) => i.id === "w1");
  assert.equal(wallItem?.isBoundingBoxOnly, true);
  assert.equal(wallItem?.polygon.length, 4);
});

test("a curved wall is drawn as an arc band in the plan", () => {
  const plan = buildFloorPlan({ id: "w", entities: { a: { id: "a", type: "wall", custom_properties: { wall_slab: {
    start_xyz_m: [2, 0, 0], direction: [-1, 0, 0], outward: [0, 0, 1], up: [0, 1, 0], thickness_m: 0.2,
    arc: { center_xyz_m: [0, 0, 0], e1: [1, 0, 0], e2: [0, 0, 1], radius_m: 2, start_angle_rad: 0, sweep_rad: Math.PI },
  } } } } } as never);
  const wall = plan.items[0];
  assert.ok(wall.polygon.length > 20);
  for (const [x, z] of wall.polygon) assert.ok([2, 2.2].some((r) => Math.abs(Math.hypot(x, z) - r) < 1e-3));
  assert.equal(wall.isBoundingBoxOnly, false);
  assert.ok(Math.abs(wall.maxZ - 2.2) < 0.01) // the pieces are chords of the arc;
});
