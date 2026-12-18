/**
 * Focused regression tests for RAM/VRAM pressure view-model & stage admission parsing:
 * - Measured RAM/VRAM formatting and pressure classification
 * - Explicit whole-device estimate / upper-bound labelling for VRAM
 * - Missing/null readings never invent values or report "normal"
 * - Stale timestamp detection
 * - Stage admission & RSS metrics parsing in `parseJobStages`
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildResourcePressureView,
  RESOURCE_STALE_AFTER_MS,
} from "../../src/lib/api/resource-pressure.ts";
import { parseJobStages } from "../../src/lib/api/job-stages.ts";
import { attentionItems } from "../../src/lib/dashboard/attention-model.ts";

test("buildResourcePressureView formats measured RAM and labels whole-device VRAM as an estimate", () => {
  const now = Date.parse("2026-12-18T10:00:00Z");
  const view = buildResourcePressureView(
    {
      measured_at: "2026-12-18T09:59:55Z",
      ram: { available_mb: 6144, total_mb: 16384, process_rss_mb: 1536 },
      vram: { free_mb: 4096, total_mb: 8192, source: "nvidia-smi", scope: "whole_device" },
    },
    now,
  );

  assert.equal(view.stale, false);
  assert.equal(view.overall, "normal");
  assert.equal(view.ram.summary, "RAM: 6.0 GB / 16.0 GB free");
  assert.equal(view.ram.detail, "Worker RSS 1.5 GB");
  assert.equal(view.vram.summary, "VRAM: 4.0 GB / 8.0 GB free");
  assert.equal(view.vram.isEstimate, true);
  assert.match(view.vram.detail ?? "", /Whole-device estimate \/ upper bound/);
  assert.match(view.vram.detail ?? "", /nvidia-smi/);
});

test("buildResourcePressureView flags high/elevated pressure only from measured numbers", () => {
  const now = Date.parse("2026-12-18T10:00:00Z");
  const high = buildResourcePressureView(
    {
      measured_at: "2026-12-18T09:59:50Z",
      ram: { available_mb: 900, total_mb: 16384, process_rss_mb: null },
      vram: { free_mb: 1800, total_mb: 8192, source: "torch", scope: "whole_device" },
    },
    now,
  );
  assert.equal(high.ram.level, "high");
  assert.equal(high.vram.level, "elevated");
  assert.equal(high.overall, "high");
  assert.equal(high.ram.detail, null);
});

test("buildResourcePressureView handles missing/null readings without inventing values", () => {
  const now = Date.parse("2026-12-18T10:00:00Z");
  const missingVram = buildResourcePressureView(
    {
      measured_at: "2026-12-18T09:59:55Z",
      ram: { available_mb: 4096, total_mb: null, process_rss_mb: null },
      vram: { free_mb: null, total_mb: null, source: "unknown", scope: "unavailable" },
    },
    now,
  );
  assert.equal(missingVram.ram.summary, "RAM: 4.0 GB free");
  assert.equal(missingVram.vram.level, "unavailable");
  assert.equal(missingVram.vram.summary, "VRAM: Unavailable");
  assert.equal(missingVram.vram.isEstimate, false);

  const empty = buildResourcePressureView(null, now);
  assert.equal(empty.overall, "unavailable");
  assert.equal(empty.ram.summary, "RAM: Not measured");
  assert.equal(empty.vram.summary, "VRAM: Unavailable");
  assert.equal(empty.stale, true);
});

test("buildResourcePressureView flags stale or missing timestamps", () => {
  const now = Date.parse("2026-12-18T10:00:00Z");
  const stale = buildResourcePressureView(
    {
      measured_at: new Date(now - RESOURCE_STALE_AFTER_MS - 15_000).toISOString(),
      ram: { available_mb: 8192, total_mb: 16384, process_rss_mb: 512 },
      vram: { free_mb: null, total_mb: null, source: "unknown", scope: "unavailable" },
    },
    now,
  );
  assert.equal(stale.stale, true);
  assert.match(stale.staleReason ?? "", /45s ago/);

  const noTs = buildResourcePressureView(
    {
      measured_at: null,
      ram: { available_mb: 8192, total_mb: 16384, process_rss_mb: null },
      vram: { free_mb: null, total_mb: null, source: "unknown", scope: "unavailable" },
    },
    now,
  );
  assert.equal(noTs.stale, true);
  assert.match(noTs.staleReason ?? "", /missing/);
});

test("parseJobStages extracts admission and RSS metrics only when recorded", () => {
  const stages = parseJobStages({
    items: [
      {
        name: "reconstruct",
        status: "degraded",
        attempt: 1,
        duration_s: 42.3,
        warnings: ["deferred for memory"],
        error: null,
        metrics: {
          admission_need_ram_mb: 2500,
          admission_need_vram_mb: 0,
          admission_waited_s: 12.4,
          peak_rss_mb: 3100,
        },
      },
      {
        name: "evidence_resolve",
        status: "succeeded",
        attempt: 1,
        duration_s: 0.4,
        warnings: [],
        error: null,
        metrics: {},
      },
    ],
  });

  assert.deepEqual(stages[0].resources, {
    needRamMb: 2500,
    needVramMb: 0,
    waitedS: 12.4,
    refused: false,
    peakRssMb: 3100,
  });
  assert.equal(stages[1].resources, undefined);
});

test("attentionItems surfaces deferred and recovered job states honestly", () => {
  const now = new Date("2026-12-18T10:00:00Z");
  const items = attentionItems(
    [
      {
        id: "j-def",
        type: "RECONSTRUCT_SESSION",
        entity_type: "session",
        entity_id: "s-1",
        status: "running",
        stage: "deferred_memory:reconstruct",
        attempts: 1,
        error: null,
        worker_id: "w-1",
        created_at: "2026-12-18T09:59:00Z",
        admission: {
          state: "deferred",
          stage: "reconstruct",
          reason: "RAM: need 2500 MB + 768 MB reserve, 1200 MB available",
        },
      },
      {
        id: "j-rec",
        type: "RECONSTRUCT_SESSION",
        entity_type: "session",
        entity_id: "s-2",
        status: "queued",
        stage: null,
        attempts: 1,
        error: null,
        worker_id: null,
        created_at: "2026-12-18T09:58:00Z",
        payload: { recovered_from: "stale" },
      },
    ],
    now,
  );

  assert.equal(items.length, 2);
  assert.match(items[0].detail ?? "", /Deferred \(waiting for memory\)/);
  assert.match(items[1].detail ?? "", /Recovered from stale; queued for retry/);
});
