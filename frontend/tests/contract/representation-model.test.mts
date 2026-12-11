import { test } from "node:test";
import assert from "node:assert/strict";
import { listEntityRepresentations } from "../../src/lib/studio/representation-model.ts";

test("listEntityRepresentations preserves geometry identity, units, and honest unavailable reasons", () => {
  const reps = listEntityRepresentations(
    {
      id: "wall-1",
      type: "wall",
      geometry_ids: ["g-mesh"],
      provenance: "OBSERVED",
      confidence: 0.9,
    },
    {
      id: "w1",
      coordinate_frame: "sfm_local",
      entities: {},
      geometries: {
        "g-mesh": {
          id: "g-mesh",
          type: "mesh",
          vertex_count: 100,
          triangle_count: 180,
          length_units: "sfm_gauge",
          is_physically_metric: false,
          bounds_min: { x: 0, y: 0, z: 0 },
          bounds_max: { x: 1, y: 2, z: 0.2 },
        },
      },
    },
  );
  const mesh = reps.find((r) => r.kind === "mesh");
  assert.equal(mesh?.available, true);
  assert.equal(mesh?.lengthUnits, "sfm_gauge");
  assert.equal(mesh?.isMetric, false);

  const fp = reps.find((r) => r.kind === "footprint");
  assert.equal(fp?.available, false);
  assert.ok(fp?.unavailableReason);
});
