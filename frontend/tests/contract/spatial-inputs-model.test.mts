/**
 * The "Spatial inputs" row of the Evidence panel: only counts the server's payload, never fills gaps.
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { describeSpatialInputs } from "../../src/lib/api/spatial-inputs-model.ts";

test("counts observations, masks and cross-view matches and names the scale basis", () => {
  assert.equal(
    describeSpatialInputs({
      observations: [{ has_mask: true }, { has_mask: false }, { has_mask: false }],
      cross_view_associations: [{}],
      scale_state: { basis: "relative" },
    }),
    "3 obs (1 masked), 1 matches, scale relative",
  );
});
