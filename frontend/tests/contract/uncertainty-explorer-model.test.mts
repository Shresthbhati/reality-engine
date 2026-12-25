import { test } from "node:test";
import assert from "node:assert/strict";
import { extractUncertainEntities } from "../../src/lib/studio/uncertainty-explorer-model.ts";

test("extractUncertainEntities flags low confidence, missing geometry, and hypothesis conflicts", () => {
  const list = extractUncertainEntities({
    id: "w1",
    entities: {
      b1: { id: "b1", type: "building", name: "Building" },
      w1: { id: "w1", type: "wall", name: "Solid Wall", confidence: 0.92, geometry_ids: ["g1"] },
      w2: { id: "w2", type: "wall", name: "Weak Wall", confidence: 0.31, geometry_ids: [] },
      w3: {
        id: "w3",
        type: "door",
        name: "Disputed Door",
        confidence: 0.7,
        geometry_ids: ["g2"],
        custom_properties: { hypotheses: { class: { has_conflict: true } } },
      },
    },
  });

  assert.equal(list.length, 2);
  assert.equal(list[0].id, "w2");
  assert.equal(list[0].reasons.length, 2);
  assert.equal(list[1].id, "w3");
  assert.equal(list[1].hasConflict, true);
});
