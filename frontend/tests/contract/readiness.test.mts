import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  classifyReconstructionState,
  isReadinessStale,
  parseAdmissionFailure,
  READINESS_STALE_MS,
} from "../../src/lib/api/readiness.ts";
import type { WorldStatus } from "../../src/lib/api/reconstructions.ts";

function makeStatus(overrides: Partial<WorldStatus>): WorldStatus {
  return {
    world_id: "w-1",
    name: "Test World",
    state: "FAILED",
    state_label: "Failed",
    in_progress: false,
    job: {
      id: "job-1",
      status: "failed",
      stage: "reconstructing",
      session_id: "sess-1",
      created_at: "2026-12-12T00:00:00Z",
    },
    has_model: false,
    model: null,
    last_run: null,
    evidence: [],
    evidence_summary: { count: 0, headline: null, quality: [], excluded: [] },
    guidance: [],
    capture_quality: null,
    versions: [],
    failure: null,
    ...overrides,
  };
}

test("parseAdmissionFailure extracts RAM requirement and reserve without inventing missing fields", () => {
  const parsed = parseAdmissionFailure(
    "admission refused: insufficient memory after waiting 30s: RAM: need 2500 MB + 768 MB reserve, 313 MB available",
  );
  assert.ok(parsed);
  assert.equal(parsed.isAdmissionRefusal, true);
  assert.equal(parsed.waitedSeconds, 30);
  assert.deepEqual(parsed.ram, { requiredMb: 2500, reserveMb: 768, availableMb: 313 });
  assert.equal(parsed.vram, null);
});

test("parseAdmissionFailure extracts VRAM free or unavailable detail", () => {
  const withFree = parseAdmissionFailure(
    "admission refused: insufficient memory after waiting 0s: VRAM: need 2000 MB, 512 MB free",
  );
  assert.ok(withFree);
  assert.equal(withFree.waitedSeconds, 0);
  assert.deepEqual(withFree.vram, { requiredMb: 2000, freeMb: 512, detail: null });

  const unavailable = parseAdmissionFailure(
    "admission refused: insufficient memory after waiting 30s: VRAM: need 2000 MB but no GPU memory reading is available (nvidia-smi unavailable)",
  );
  assert.ok(unavailable);
  assert.deepEqual(unavailable.vram, {
    requiredMb: 2000,
    freeMb: null,
    detail: "no GPU memory reading is available (nvidia-smi unavailable)",
  });
});

test("parseAdmissionFailure returns null for non-resource failures", () => {
  assert.equal(parseAdmissionFailure("COLMAP failed with exit code 1"), null);
  assert.equal(parseAdmissionFailure(null), null);
});

test("classifyReconstructionState distinguishes resource_refused, queued, running, degraded, failed, cancelled, succeeded", () => {
  const refused = classifyReconstructionState(
    makeStatus({
      state: "FAILED",
      state_label: "Failed",
      failure: {
        kind: "error",
        message: "admission refused: insufficient memory after waiting 30s: RAM: need 2500 MB + 768 MB reserve, 313 MB available",
        job_id: "job-1",
      },
    }),
  );
  assert.equal(refused.category, "resource_refused");
  assert.equal(refused.label, "Resource refused");
  assert.ok(refused.admission?.ram);

  const queued = classifyReconstructionState(
    makeStatus({
      state: "ANALYZING",
      state_label: "Analyzing evidence",
      in_progress: true,
      job: { id: "j2", status: "queued", stage: null, session_id: "s1", created_at: null },
    }),
  );
  assert.equal(queued.category, "queued");
  assert.equal(queued.label, "Queued");

  const running = classifyReconstructionState(
    makeStatus({
      state: "RECONSTRUCTING",
      state_label: "Reconstructing",
      in_progress: true,
      job: { id: "j3", status: "running", stage: "reconstructing", session_id: "s1", created_at: null },
    }),
  );
  assert.equal(running.category, "running");

  const partial = classifyReconstructionState(
    makeStatus({ state: "PARTIALLY_COMPLETE", state_label: "Partially complete", in_progress: false, job: null }),
  );
  assert.equal(partial.category, "degraded");

  const cancelled = classifyReconstructionState(
    makeStatus({ state: "CANCELLED", state_label: "Cancelled", in_progress: false }),
  );
  assert.equal(cancelled.category, "cancelled");

  const succeeded = classifyReconstructionState(
    makeStatus({ state: "READY_TO_INSPECT", state_label: "Ready to inspect", in_progress: false }),
  );
  assert.equal(succeeded.category, "succeeded");
});

test("isReadinessStale detects stale timestamps after threshold", () => {
  const now = Date.parse("2026-12-12T12:01:00.000Z");
  assert.equal(isReadinessStale("2026-12-12T12:00:50.000Z", now), false);
  assert.equal(isReadinessStale(new Date(now - READINESS_STALE_MS - 1).toISOString(), now), true);
  assert.equal(isReadinessStale(null, now), false);
});

test("ReadinessPanel and ReconstructionStatusBar follow semantic token & refusal-retry contracts", () => {
  const panelSrc = readFileSync(
    new URL("../../src/components/reconstruct/ReadinessPanel.tsx", import.meta.url),
    "utf8",
  );
  const barSrc = readFileSync(
    new URL("../../src/components/reconstruct/ReconstructionStatusBar.tsx", import.meta.url),
    "utf8",
  );

  for (const src of [panelSrc, barSrc]) {
    assert.equal(/\b(?:text|bg)-neutral-/.test(src), false, "Must not use raw neutral palette classes");
    assert.equal(/\b(?:text|bg)-(?:white|black)\b/.test(src), false, "Must not use raw white/black classes");
  }
  assert.match(barSrc, /classification\.category === "resource_refused"/);
  assert.match(barSrc, /data-testid="recheck-readiness"/);
  assert.match(panelSrc, /Not reported by backend/);

  const settingsSrc = readFileSync(
    new URL("../../src/app/(desktop)/settings/page.tsx", import.meta.url),
    "utf8",
  );
  const captureSrc = readFileSync(
    new URL("../../src/app/(desktop)/capture/page.tsx", import.meta.url), // /reconstruct redirects here
    "utf8",
  );
  const pipelineSrc = readFileSync(
    new URL("../../src/components/pipeline/PipelineGraph.tsx", import.meta.url),
    "utf8",
  );
  assert.match(settingsSrc, /ReadinessPanel/);
  assert.match(captureSrc, /reconstruct-readiness-toggle/);
  assert.match(pipelineSrc, /pipeline-admission-alert/);
});
