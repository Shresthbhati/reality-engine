/**
 * UI08 Deliveries: one list, newest first, every row names its version or says it is unknown.
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { mergeDeliveries } from "../../src/lib/deliveries/deliveries-model.ts";

const world = { worldId: "w1", worldName: "House" };

test("one list, newest first; exports are dated too; rows without a date come last", () => {
  const rows = mergeDeliveries(
    [{ ...world, artifact_id: "e1", kind: "export:ifc", built_from_version_id: "v3", stale: false, created_at: "2026-12-10T00:00:00+00:00", download_url: "/api/worlds/w1/export/abc/download?format=ifc" }],
    [{ ...world, id: "r1", title: "Survey", created_at: "2026-12-01T00:00:00Z", version_id: null }],
    [{ ...world, id: "s1", label: "Client", share_url: "/shared/t", created_at: "2026-12-20T00:00:00Z", expires_at: null, revoked_at: null, is_active: true }],
  );
  assert.deepEqual(rows.map((r) => r.key), ["link-s1", "export-e1", "report-r1"]);
  assert.deepEqual(rows[1]!.download, { url: "/api/worlds/w1/export/abc/download?format=ifc", filename: "House.ifc" });
});

test("every row has a version; an unknown one says so and is not the current one", () => {
  const rows = mergeDeliveries(
    [
      { ...world, artifact_id: "e1", kind: "export:ifc", built_from_version_id: null, stale: false, created_at: null, download_url: null },
      { ...world, artifact_id: "e2", kind: "export:glb", built_from_version_id: "v1", stale: true, created_at: null, download_url: null },
    ],
    [],
    [{ ...world, id: "s1", label: null, share_url: "/shared/t", created_at: null, expires_at: null, revoked_at: "2026-12-02T00:00:00Z", is_active: false }],
  );
  assert.equal(rows[0]!.download, undefined);
  assert.deepEqual(rows.map((r) => [r.type, r.version, r.status]), [
    ["IFC", "Version unknown", "Version unknown"],
    ["GLB", "v1", "Older version"],
    ["Share link", "Version unknown", "Revoked"],
  ]);
});
