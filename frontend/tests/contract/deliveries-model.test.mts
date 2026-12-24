/**
 * UI08 Deliveries: one list, newest first, every row names its version or says it is unknown.
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { mergeDeliveries } from "../../src/lib/deliveries/deliveries-model.ts";

const world = { worldId: "w1", worldName: "House" };

test("one list, newest first; rows without a date come last in the order given", () => {
  const rows = mergeDeliveries(
    [{ ...world, artifact_id: "e1", kind: "export:ifc", built_from_version_id: "v3", stale: false }],
    [{ ...world, id: "r1", title: "Survey", created_at: "2026-12-01T00:00:00Z", version_id: null }],
    [{ ...world, id: "s1", label: "Client", share_url: "/shared/t", created_at: "2026-12-20T00:00:00Z", expires_at: null, revoked_at: null, is_active: true }],
  );
  assert.deepEqual(rows.map((r) => r.key), ["link-s1", "report-r1", "export-e1"]);
  assert.equal(rows[2]!.created, null);
});

test("every row has a version; an unknown one says so and is not the current one", () => {
  const rows = mergeDeliveries(
    [
      { ...world, artifact_id: "e1", kind: "export:ifc", built_from_version_id: null, stale: false },
      { ...world, artifact_id: "e2", kind: "export:glb", built_from_version_id: "v1", stale: true },
    ],
    [],
    [{ ...world, id: "s1", label: null, share_url: "/shared/t", created_at: null, expires_at: null, revoked_at: "2026-12-02T00:00:00Z", is_active: false }],
  );
  assert.deepEqual(rows.map((r) => [r.type, r.version, r.status]), [
    ["IFC", "Version unknown", "Version unknown"],
    ["GLB", "v1", "Older version"],
    ["Share link", "Version unknown", "Revoked"],
  ]);
});
