import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildRoomBoundaryCorrectionPayload,
  createRoomBoundaryDraft,
  deleteBoundaryVertex,
  insertBoundaryVertex,
  moveBoundaryVertex,
  revertRoomBoundaryDraft,
} from "../../src/lib/studio/room-boundary-model.ts";

test("room boundary draft supports insert, move, delete, revert, and validated payload generation", () => {
  const square = [
    { x: 0, z: 0 },
    { x: 4, z: 0 },
    { x: 4, z: 4 },
    { x: 0, z: 4 },
  ];
  let draft = createRoomBoundaryDraft("room-1", square, 0.25);
  assert.equal(draft.dirty, false);
  assert.equal(draft.area, 16);
  assert.equal(draft.perimeter, 16);

  draft = insertBoundaryVertex(draft, 0);
  assert.equal(draft.vertices.length, 5);
  assert.equal(draft.dirty, true);

  // Move inserted vertex to create self-intersection -> validation catches it
  const bad = moveBoundaryVertex(draft, 1, { x: 2, z: 5 });
  assert.equal(bad.validation.valid, false);
  assert.throws(() => buildRoomBoundaryCorrectionPayload(bad));

  // Delete inserted vertex -> back to 16 area
  const clean = deleteBoundaryVertex(draft, 1);
  assert.equal(clean.vertices.length, 4);
  assert.equal(clean.validation.valid, true);
  const payload = buildRoomBoundaryCorrectionPayload(clean);
  assert.equal((payload.footprint_polygon_xyz_m as number[][])[0][1], 0.25);

  const reverted = revertRoomBoundaryDraft(clean);
  assert.equal(reverted.dirty, false);
});
