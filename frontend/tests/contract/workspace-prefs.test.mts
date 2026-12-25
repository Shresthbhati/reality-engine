import { test } from "node:test";
import assert from "node:assert/strict";
import { sanitizeRestoredPrefs } from "../../src/lib/workspace/workspace-prefs.ts";

test("sanitizeRestoredPrefs drops stale entity/storey selections not present in active WorldIR", () => {
  const activeIds = new Set(["room-1", "wall-1", "storey-1"]);
  const restored = sanitizeRestoredPrefs(
    {
      viewMode: "split",
      selectedEntityId: "deleted-wall-99",
      selectedStoreyId: "storey-1",
      navOpen: false,
      inspectorOpen: true,
    },
    activeIds,
  );
  assert.equal(restored.viewMode, "split");
  assert.equal(restored.selectedEntityId, null);
  assert.equal(restored.selectedStoreyId, "storey-1");
  assert.equal(restored.navOpen, false);
  assert.equal(restored.inspectorOpen, true);
});
