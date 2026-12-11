import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildOpeningHostCorrectionPayload,
  listHostWallOptions,
  validateOpeningHost,
  validateWallDimensions,
} from "../../src/lib/studio/wall-opening-editor-model.ts";

test("opening host validation rejects non-walls, missing entities, and self-hosting", () => {
  const world = {
    id: "w1",
    entities: {
      "door-1": { id: "door-1", type: "door" },
      "room-1": { id: "room-1", type: "room" },
      "wall-1": { id: "wall-1", type: "wall", name: "North Wall" },
    },
  };
  const opts = listHostWallOptions(world);
  assert.deepEqual(opts, [{ id: "wall-1", label: "North Wall" }]);

  assert.equal(validateOpeningHost(world.entities["door-1"], "room-1", world).valid, false);
  assert.equal(validateOpeningHost(world.entities["door-1"], "missing", world).valid, false);
  assert.equal(validateOpeningHost(world.entities["door-1"], "door-1", world).valid, false);
  assert.deepEqual(buildOpeningHostCorrectionPayload(world.entities["door-1"], "wall-1", world), {
    host_wall_id: "wall-1",
  });

  assert.equal(validateWallDimensions({ thicknessM: -0.2 }).valid, false);
  assert.equal(validateWallDimensions({ thicknessM: 0.25, heightM: 3.0 }).valid, true);
});
