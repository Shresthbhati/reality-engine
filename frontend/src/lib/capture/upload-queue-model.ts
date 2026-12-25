/**
 * Pure, React-free bounded upload queue model for large photo sets.
 *
 * Aligns with `apps/api/routes_misc.py` (`POST /api/uploads?session_id=...`):
 *   - Per-file size limit: UPLOAD_MAX_BYTES (default 1 GiB)
 *   - Per-session file limit: UPLOAD_MAX_FILES_PER_SESSION (default 2000)
 *   - Empty files (0 bytes) refused with 400
 *   - Unsupported media refused with 415
 *   - Successful 201 returns { upload_id, evidence_id, job_id, checksum, deduplicated? }
 */

import { isApiError } from "../api/client.ts";
import type { UploadResult } from "../api/types.ts";
import { isSupportedMediaFile } from "../reconstruct/upload-files.ts";

export const MAX_UPLOAD_BYTES = 1024 * 1024 * 1024; // 1 GiB (apps/api/routes_misc.py _max_upload_bytes)
export const MAX_FILES_PER_SESSION = 2000; // apps/api/routes_misc.py _max_files_per_session
export const DEFAULT_UPLOAD_CONCURRENCY = 4;

export type UploadItemStatus =
  | "queued"
  | "uploading"
  | "accepted"
  | "failed"
  | "rejected"
  | "cancelled";

export interface UploadQueueItem {
  id: string;
  fileKey: string;
  file: File;
  name: string;
  size: number;
  status: UploadItemStatus;
  reason: string | null;
  retryable: boolean;
  evidenceId: string | null;
  uploadId: string | null;
  jobId: string | null;
  deduplicated: boolean;
  attempts: number;
}

export interface QueueSummary {
  total: number;
  queued: number;
  uploading: number;
  accepted: number;
  failed: number;
  rejected: number;
  cancelled: number;
  deduplicated: number;
  uniqueEvidenceCount: number;
  acceptedBytes: number;
  uploadableBytes: number;
  percent: number;
  isActive: boolean;
  hasRetryable: boolean;
}

export function fileFingerprint(file: Pick<File, "name" | "size">): string {
  return `${file.name}::${file.size}`;
}

function formatLimit(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(0)} GiB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(0)} MiB`;
  return `${bytes} bytes`;
}

export function enqueueFiles(
  existing: ReadonlyArray<UploadQueueItem>,
  picked: ReadonlyArray<File>,
  opts: { maxBytes?: number; maxFilesPerSession?: number } = {},
): { next: UploadQueueItem[]; addedCount: number; skippedDuplicates: number; rejectedCount: number } {
  const maxBytes = opts.maxBytes ?? MAX_UPLOAD_BYTES;
  const maxFiles = opts.maxFilesPerSession ?? MAX_FILES_PER_SESSION;

  const seenKeys = new Set(existing.map((i) => i.fileKey));
  // Count items already occupying session upload slots (accepted, uploading, queued, or retryable).
  let sessionSlotsUsed = existing.filter(
    (i) => i.status === "accepted" || i.status === "uploading" || i.status === "queued" || i.status === "failed" || i.status === "cancelled",
  ).length;

  const next = [...existing];
  let addedCount = 0;
  let skippedDuplicates = 0;
  let rejectedCount = 0;
  let seq = existing.length;

  for (const file of picked) {
    const key = fileFingerprint(file);
    if (seenKeys.has(key)) {
      skippedDuplicates += 1;
      continue;
    }
    seenKeys.add(key);

    let status: UploadItemStatus = "queued";
    let reason: string | null = null;

    if (file.size === 0) {
      status = "rejected";
      reason = "Empty file (0 bytes).";
      rejectedCount += 1;
    } else if (!isSupportedMediaFile(file)) {
      status = "rejected";
      reason = "Unsupported file type (accepted: photos and videos).";
      rejectedCount += 1;
    } else if (file.size > maxBytes) {
      status = "rejected";
      reason = `File exceeds the ${formatLimit(maxBytes)} per-file limit.`;
      rejectedCount += 1;
    } else if (sessionSlotsUsed >= maxFiles) {
      status = "rejected";
      reason = `Exceeds the ${maxFiles}-file per-session upload limit.`;
      rejectedCount += 1;
    } else {
      sessionSlotsUsed += 1;
    }

    seq += 1;
    next.push({
      id: `uq_${seq}_${key}`,
      fileKey: key,
      file,
      name: file.name,
      size: file.size,
      status,
      reason,
      retryable: false,
      evidenceId: null,
      uploadId: null,
      jobId: null,
      deduplicated: false,
      attempts: 0,
    });
    addedCount += 1;
  }

  return { next, addedCount, skippedDuplicates, rejectedCount };
}

export function summarizeQueue(items: ReadonlyArray<UploadQueueItem>): QueueSummary {
  let queued = 0;
  let uploading = 0;
  let accepted = 0;
  let failed = 0;
  let rejected = 0;
  let cancelled = 0;
  let deduplicated = 0;
  const uniqueEvidenceIds = new Set<string>();
  let acceptedBytes = 0;
  let uploadableBytes = 0;

  for (const item of items) {
    if (item.status !== "rejected") {
      uploadableBytes += item.size;
    }
    switch (item.status) {
      case "queued":
        queued += 1;
        break;
      case "uploading":
        uploading += 1;
        break;
      case "accepted":
        accepted += 1;
        acceptedBytes += item.size;
        if (item.deduplicated) deduplicated += 1;
        if (item.evidenceId) uniqueEvidenceIds.add(item.evidenceId);
        break;
      case "failed":
        failed += 1;
        break;
      case "rejected":
        rejected += 1;
        break;
      case "cancelled":
        cancelled += 1;
        break;
    }
  }

  const uploadableCount = items.length - rejected;
  const percent =
    uploadableCount === 0
      ? 0
      : uploadableBytes > 0
        ? Math.min(100, Math.round((acceptedBytes / uploadableBytes) * 100))
        : Math.min(100, Math.round((accepted / uploadableCount) * 100));

  return {
    total: items.length,
    queued,
    uploading,
    accepted,
    failed,
    rejected,
    cancelled,
    deduplicated,
    uniqueEvidenceCount: uniqueEvidenceIds.size,
    acceptedBytes,
    uploadableBytes,
    percent,
    isActive: uploading > 0 || queued > 0,
    hasRetryable: failed > 0 || cancelled > 0,
  };
}

export function classifyUploadError(err: unknown): {
  reason: string;
  retryable: boolean;
  terminalStatus: "failed" | "rejected";
} {
  if (isApiError(err)) {
    const permanent = err.status === 400 || err.status === 413 || err.status === 415 || err.status === 422;
    return {
      reason: err.message,
      retryable: !permanent,
      terminalStatus: permanent ? "rejected" : "failed",
    };
  }
  const message = err instanceof Error ? err.message : String(err);
  return {
    reason: message || "Upload failed.",
    retryable: true,
    terminalStatus: "failed",
  };
}

/** Re-queues ONLY failed or cancelled items. Accepted and rejected items are preserved untouched. */
export function markRetryItems(items: ReadonlyArray<UploadQueueItem>): UploadQueueItem[] {
  return items.map((item) =>
    item.status === "failed" || item.status === "cancelled"
      ? { ...item, status: "queued", reason: null, retryable: false }
      : item,
  );
}

/** Marks any queued or uploading items as cancelled while preserving accepted items. */
export function markCancelledItems(items: ReadonlyArray<UploadQueueItem>): UploadQueueItem[] {
  return items.map((item) =>
    item.status === "queued" || item.status === "uploading"
      ? { ...item, status: "cancelled", reason: "Cancelled by user.", retryable: true }
      : item,
  );
}

export interface BoundedQueueCallbacks {
  onStart: (id: string) => void;
  onSuccess: (id: string, result: UploadResult) => void;
  onFailure: (id: string, info: { reason: string; retryable: boolean; terminalStatus: "failed" | "rejected" }) => void;
  onCancel: (id: string) => void;
}

/**
 * Executes `items` whose status is `"queued"` with at most `concurrency` in-flight uploads.
 * Respects `signal` for explicit cancellation. Never treats a failed/missing-evidence response as accepted.
 */
export async function runBoundedUploadQueue(
  items: ReadonlyArray<UploadQueueItem>,
  uploadFn: (file: File, signal: AbortSignal) => Promise<UploadResult>,
  callbacks: BoundedQueueCallbacks,
  opts: { concurrency?: number; signal?: AbortSignal } = {},
): Promise<void> {
  const concurrency = Math.max(1, Math.floor(opts.concurrency ?? DEFAULT_UPLOAD_CONCURRENCY));
  const queue = items.filter((i) => i.status === "queued");
  if (queue.length === 0) return;

  let cursor = 0;
  const worker = async (): Promise<void> => {
    for (;;) {
      if (opts.signal?.aborted) return;
      const idx = cursor;
      cursor += 1;
      if (idx >= queue.length) return;
      const item = queue[idx];

      callbacks.onStart(item.id);
      try {
        const result = await uploadFn(item.file, opts.signal ?? new AbortController().signal);
        if (!result || typeof result.evidence_id !== "string" || !result.evidence_id) {
          callbacks.onFailure(item.id, {
            reason: "Server did not return an evidence_id; upload could not be confirmed.",
            retryable: true,
            terminalStatus: "failed",
          });
          continue;
        }
        callbacks.onSuccess(item.id, result);
      } catch (err) {
        if (opts.signal?.aborted || (err instanceof Error && err.name === "AbortError")) {
          callbacks.onCancel(item.id);
          continue;
        }
        callbacks.onFailure(item.id, classifyUploadError(err));
      }
    }
  };

  const workers = Array.from({ length: Math.min(concurrency, queue.length) }, () => worker());
  await Promise.all(workers);
}
