import { test } from "node:test";
import assert from "node:assert/strict";
import { buildEntityEvidenceGallery } from "../../src/lib/studio/evidence-gallery-model.ts";

test("buildEntityEvidenceGallery merges observations, supporting_evidence_ids, and camera poses without fabricating", () => {
  const gallery = buildEntityEvidenceGallery(
    {
      id: "wall-1",
      type: "wall",
      observations: [{ id: "ev-1", sensor_type: "camera", confidence: 0.91 }],
      custom_properties: {
        supporting_evidence_ids: ["ev-1", "ev-2"],
        appearance: { views_used: ["ev-3"] },
      },
    },
    {
      cameras: [{ evidence_id: "ev-1", position_m: [1.5, 1.6, 2.0], rotation_wxyz: [1, 0, 0, 0] }],
    },
  );

  assert.equal(gallery.length, 3);
  assert.equal(gallery[0].evidenceId, "ev-1");
  assert.equal(gallery[0].hasCameraPose, true);
  assert.deepEqual(gallery[0].cameraPositionM, [1.5, 1.6, 2.0]);

  assert.equal(gallery[1].evidenceId, "ev-2");
  assert.equal(gallery[1].hasCameraPose, false);
  assert.equal(gallery[1].cameraPositionM, null);

  assert.equal(gallery[2].evidenceId, "ev-3");
  assert.equal(gallery[2].association, "appearance_view");
});
