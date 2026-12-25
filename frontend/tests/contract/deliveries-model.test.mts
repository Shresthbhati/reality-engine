/**
 * Deliveries view model (UI08): newest first, status labels, per-type actions.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { deliveryViewModel, statusLabel, type DeliveryRow, type DeliveryStatus } from "../../src/lib/api/deliveries-model.ts";

const NOW = 1_735_689_600_000; // 2025-01-01T00:00:00Z

const row = (overrides: Partial<DeliveryRow>): DeliveryRow => ({
  id: "d-1",
  name: "Plan PDF",
  type: "Plan PDF",
  worldId: "w-1",
  worldName: "Office",
  versionId: "v-1",
  version: "v12",
  createdAt: "2024-12-31T23:00:00Z",
  status: "ready",
  scope: null,
  expiresAt: null,
  ...overrides,
});

test("newest first", () => {
  const out = deliveryViewModel(
    [row({ id: "a", createdAt: "2024-12-30T00:00:00Z" }), row({ id: "b", createdAt: "2025-01-01T00:00:00Z" })],
    NOW,
  );
  assert.deepStrictEqual(out.map((r) => r.id), ["b", "a"]);
});

test("ready → Download; share link → Revoke", () => {
  const ready = deliveryViewModel([row({ type: "GLB", status: "ready" })], NOW)[0];
  assert.strictEqual(ready.action, "Download");
  assert.strictEqual(ready.statusKind, "ready");
  const link = deliveryViewModel([row({ type: "Share link", status: "ready" })], NOW)[0];
  assert.strictEqual(link.action, "Revoke");
});

test("failed shows Failed", () => {
  const failed = deliveryViewModel([row({ status: "failed" })], NOW)[0];
  assert.strictEqual(failed.status, "Failed");
  assert.strictEqual(failed.statusKind, "failed");
  assert.strictEqual(failed.action, "—");
});

test("created uses relative time", () => {
  const out = deliveryViewModel([row({ createdAt: "2024-12-31T23:00:00Z" })], NOW)[0];
  assert.strictEqual(out.created, "1 h ago");
});

test("statusLabel", () => {
  assert.strictEqual(statusLabel("ready"), "Ready");
  assert.strictEqual(statusLabel("failed"), "Failed");
  assert.strictEqual(statusLabel("pending"), "Pending");
});
