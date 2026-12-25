import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_UPLOAD_CONCURRENCY,
  MAX_FILES_PER_SESSION,
  MAX_UPLOAD_BYTES,
  classifyUploadError,
  enqueueFiles,
  markCancelledItems,
  markRetryItems,
  runBoundedUploadQueue,
  summarizeQueue,
  type UploadQueueItem,
} from "../../src/lib/capture/upload-queue-model.ts";
import { ApiError } from "../../src/lib/api/client.ts";

function fakeFile(name: string, size = 128, type = "image/png", lastModified = 1000): File {
  const bytes = new Uint8Array(size);
  return new File([bytes], name, { type, lastModified });
}

test("enqueueFiles enforces backend limits, rejects empty/unsupported files, and deduplicates", () => {
  const valid = fakeFile("img_001.png", 256, "image/png", 10);
  const dup = fakeFile("img_001.png", 256, "image/png", 10);
  const empty = fakeFile("empty.png", 0, "image/png", 11);
  const badType = fakeFile("notes.txt", 64, "text/plain", 12);
  const oversized = {
    name: "huge.png",
    size: MAX_UPLOAD_BYTES + 1,
    type: "image/png",
    lastModified: 13,
  } as File;

  const res = enqueueFiles([], [valid, dup, empty, badType, oversized]);
  assert.equal(res.skippedDuplicates, 1);
  assert.equal(res.rejectedCount, 3);
  assert.equal(res.next.length, 4);
  assert.equal(res.next[0].status, "queued");
  assert.equal(res.next[1].status, "rejected");
  assert.match(res.next[1].reason ?? "", /Empty file/);
  assert.equal(res.next[2].status, "rejected");
  assert.match(res.next[2].reason ?? "", /Unsupported file type/);
  assert.equal(res.next[3].status, "rejected");
  assert.match(res.next[3].reason ?? "", /1 GiB/);
});

test("enqueueFiles enforces 2000-file per-session limit", () => {
  const batch = Array.from({ length: 10 }, (_, i) => fakeFile(`p_${i}.jpg`, 64, "image/jpeg", i + 1));
  const res = enqueueFiles([], batch, { maxFilesPerSession: 6 });
  assert.equal(res.next.filter((i) => i.status === "queued").length, 6);
  assert.equal(res.next.filter((i) => i.status === "rejected").length, 4);
  assert.equal(MAX_FILES_PER_SESSION, 2000);
});

test("runBoundedUploadQueue processes 120 images with bounded concurrency and retries only failed items", async () => {
  const files = Array.from({ length: 120 }, (_, i) =>
    fakeFile(`photo_${String(i).padStart(3, "0")}.png`, 100, "image/png", i + 1),
  );
  const { next: initial } = enqueueFiles([], files);
  let state: UploadQueueItem[] = initial;

  let inFlight = 0;
  let maxInFlight = 0;
  const uploadedNames: string[] = [];
  const failOnce = new Set(["photo_005.png", "photo_042.png", "photo_099.png"]);

  await runBoundedUploadQueue(
    state,
    async (file) => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await new Promise((r) => setTimeout(r, 2));
      inFlight -= 1;
      uploadedNames.push(file.name);
      if (failOnce.has(file.name)) {
        failOnce.delete(file.name);
        throw new ApiError({
          message: "Temporary 503",
          status: 503,
          code: "unavailable",
          retryable: true,
        });
      }
      return {
        upload_id: `upl_${file.name}`,
        evidence_id: `ev_${file.name}`,
        job_id: `job_${file.name}`,
        checksum: `sha_${file.name}`,
      };
    },
    {
      onStart: (id) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "uploading", attempts: it.attempts + 1 } : it));
      },
      onSuccess: (id, r) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "accepted", evidenceId: r.evidence_id } : it));
      },
      onFailure: (id, info) => {
        state = state.map((it) =>
          it.id === id ? { ...it, status: info.terminalStatus, reason: info.reason, retryable: info.retryable } : it,
        );
      },
      onCancel: () => {},
    },
    { concurrency: DEFAULT_UPLOAD_CONCURRENCY },
  );

  assert.ok(maxInFlight <= DEFAULT_UPLOAD_CONCURRENCY, `maxInFlight=${maxInFlight}`);
  assert.ok(maxInFlight >= 2, `expected concurrent uploads, got maxInFlight=${maxInFlight}`);
  const midSummary = summarizeQueue(state);
  assert.equal(midSummary.accepted, 117);
  assert.equal(midSummary.failed, 3);
  assert.equal(midSummary.percent, Math.round((117 * 100) / (120 * 100) * 100));

  // Retry failed: MUST only upload the 3 failed items, never re-uploading the 117 accepted items
  uploadedNames.length = 0;
  state = markRetryItems(state);
  await runBoundedUploadQueue(
    state,
    async (file) => {
      uploadedNames.push(file.name);
      return {
        upload_id: `upl_retry_${file.name}`,
        evidence_id: `ev_retry_${file.name}`,
        job_id: `job_retry_${file.name}`,
        checksum: `sha_${file.name}`,
      };
    },
    {
      onStart: (id) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "uploading", attempts: it.attempts + 1 } : it));
      },
      onSuccess: (id, r) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "accepted", evidenceId: r.evidence_id } : it));
      },
      onFailure: () => {},
      onCancel: () => {},
    },
    { concurrency: DEFAULT_UPLOAD_CONCURRENCY },
  );

  assert.deepEqual(uploadedNames.sort(), ["photo_005.png", "photo_042.png", "photo_099.png"]);
  const finalSummary = summarizeQueue(state);
  assert.equal(finalSummary.accepted, 120);
  assert.equal(finalSummary.failed, 0);
  assert.equal(finalSummary.percent, 100);
});

test("cancellation aborts queued/uploading items and preserves accepted items", async () => {
  const files = Array.from({ length: 20 }, (_, i) => fakeFile(`c_${i}.png`, 50, "image/png", i + 1));
  const { next: initial } = enqueueFiles([], files);
  let state: UploadQueueItem[] = initial;
  const controller = new AbortController();
  let completed = 0;

  await runBoundedUploadQueue(
    state,
    async (file, signal) => {
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, 15);
        signal.addEventListener("abort", () => {
          clearTimeout(timer);
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
      completed += 1;
      if (completed >= 4) controller.abort();
      return {
        upload_id: `upl_${file.name}`,
        evidence_id: `ev_${file.name}`,
        job_id: `job_${file.name}`,
        checksum: `sha_${file.name}`,
      };
    },
    {
      onStart: (id) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "uploading" } : it));
      },
      onSuccess: (id, r) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "accepted", evidenceId: r.evidence_id } : it));
      },
      onFailure: () => {},
      onCancel: (id) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "cancelled", retryable: true } : it));
      },
    },
    { concurrency: 2, signal: controller.signal },
  );

  state = markCancelledItems(state);
  const s = summarizeQueue(state);
  assert.ok(s.accepted >= 4, `expected >=4 accepted, got ${s.accepted}`);
  assert.ok(s.cancelled > 0, "expected remaining items cancelled");
  assert.equal(s.accepted + s.cancelled, 20);
});

test("classifyUploadError marks 4xx validation errors as rejected (non-retryable) and 5xx as failed (retryable)", () => {
  const err415 = new ApiError({ message: "not a valid photo", status: 415, code: "invalid_request", retryable: false });
  const c415 = classifyUploadError(err415);
  assert.equal(c415.terminalStatus, "rejected");
  assert.equal(c415.retryable, false);

  const err503 = new ApiError({ message: "API unreachable", status: 503, code: "unavailable", retryable: true });
  const c503 = classifyUploadError(err503);
  assert.equal(c503.terminalStatus, "failed");
  assert.equal(c503.retryable, true);
});

test("deduplicated 201 responses are accepted, retain canonical evidence_id, distinguish unique count, and are never retried", async () => {
  const files = Array.from({ length: 4 }, (_, i) => fakeFile(`dup_${i}.png`, 100, "image/png", i + 1));
  const { next: initial } = enqueueFiles([], files);
  let state: UploadQueueItem[] = initial;
  let seq = 0;

  await runBoundedUploadQueue(
    state,
    async (file) => {
      seq += 1;
      return {
        upload_id: `upl_${file.name}`,
        evidence_id: "ev_canonical_001",
        job_id: `job_${file.name}`,
        checksum: "sha_shared",
        deduplicated: seq > 1,
      };
    },
    {
      onStart: (id) => {
        state = state.map((it) => (it.id === id ? { ...it, status: "uploading", attempts: it.attempts + 1 } : it));
      },
      onSuccess: (id, r) => {
        state = state.map((it) =>
          it.id === id
            ? {
                ...it,
                status: "accepted",
                retryable: false,
                evidenceId: r.evidence_id,
                uploadId: r.upload_id,
                jobId: r.job_id,
                deduplicated: Boolean(r.deduplicated),
              }
            : it,
        );
      },
      onFailure: () => {
        assert.fail("deduplicated 201 response must not trigger onFailure");
      },
      onCancel: () => {},
    },
    { concurrency: 4 },
  );

  const summary = summarizeQueue(state);
  assert.equal(summary.total, 4);
  assert.equal(summary.accepted, 4);
  assert.equal(summary.uniqueEvidenceCount, 1);
  assert.equal(summary.deduplicated, 3);
  assert.equal(summary.failed, 0);
  assert.equal(summary.hasRetryable, false);
  assert.equal(summary.percent, 100);
  assert.ok(state.every((it) => it.status === "accepted" && it.evidenceId === "ev_canonical_001" && !it.retryable));

  // markRetryItems must leave all deduplicated/accepted items untouched
  const afterRetry = markRetryItems(state);
  assert.ok(afterRetry.every((it) => it.status === "accepted"));
});
