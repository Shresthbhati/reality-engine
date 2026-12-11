import { test } from "node:test";
import assert from "node:assert/strict";
import { filterEntityDiffsByCategory, summarizeDiffCategories } from "../../src/lib/studio/version-diff-model.ts";

test("version diff categorizes classification, relationship, confidence, provenance, and geometry diffs", () => {
  const diff = {
    from_world_id: "w1",
    to_world_id: "w2",
    summary: { entities_added: 0, entities_removed: 0, entities_modified: 2 },
    entity_diffs: [
      {
        entity_id: "wall-1",
        kind: "modified" as const,
        changes: [
          { field: "type", old: "other", new: "wall" },
          { field: "confidence", old: 0.4, new: 0.9 },
        ],
      },
      {
        entity_id: "door-1",
        kind: "modified" as const,
        changes: [{ field: "host_wall_id", old: "wall-0", new: "wall-1" }],
      },
    ],
    geometry_diffs: [{ geometry_id: "g1", kind: "modified" as const, changes: [] }],
  };

  const counts = summarizeDiffCategories(diff);
  assert.equal(counts.all, 3);
  assert.equal(counts.classification, 1);
  assert.equal(counts.confidence, 1);
  assert.equal(counts.relationships, 1);
  assert.equal(counts.geometry, 1);

  assert.deepEqual(
    filterEntityDiffsByCategory(diff.entity_diffs, "relationships").map((d) => d.entity_id),
    ["door-1"],
  );
});
