"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  FolderUp,
  ImagePlus,
  Loader2,
  Play,
  RotateCcw,
  UploadCloud,
  XCircle,
} from "lucide-react";
import { createSession, reconstructSession } from "@/lib/api/sessions";
import { uploadEvidence } from "@/lib/api/evidence";
import { isApiError } from "@/lib/api/client";
import { isImageFile } from "@/lib/reconstruct/upload-files";
import {
  DEFAULT_UPLOAD_CONCURRENCY,
  enqueueFiles,
  markCancelledItems,
  markRetryItems,
  runBoundedUploadQueue,
  summarizeQueue,
  type UploadItemStatus,
  type UploadQueueItem,
} from "@/lib/capture/upload-queue-model";
import { cn } from "@/lib/utils";

const PAGE_SIZE = 25;

type FilterTab = "all" | "failed" | "rejected" | "accepted" | "pending";

async function filesFromDrop(dt: DataTransfer): Promise<File[]> {
  const items = Array.from(dt.items ?? []);
  const entries = items
    .map((i) => (typeof i.webkitGetAsEntry === "function" ? i.webkitGetAsEntry() : null))
    .filter((e): e is FileSystemEntry => e !== null);
  if (entries.length === 0) return Array.from(dt.files);

  const out: File[] = [];
  const walk = async (entry: FileSystemEntry): Promise<void> => {
    if (entry.isFile) {
      const file = await new Promise<File>((res, rej) =>
        (entry as FileSystemFileEntry).file(res, rej),
      );
      out.push(file);
    } else if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      for (;;) {
        const batch = await new Promise<FileSystemEntry[]>((res, rej) =>
          reader.readEntries(res, rej),
        );
        if (batch.length === 0) break;
        for (const child of batch) await walk(child);
      }
    }
  };
  for (const e of entries) await walk(e);
  return out;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function statusBadgeClass(status: UploadItemStatus): string {
  switch (status) {
    case "accepted":
      return "bg-success-subtle text-success border-success/30";
    case "uploading":
      return "bg-accent-subtle text-accent border-accent/30";
    case "failed":
      return "bg-error-subtle text-error border-error/30";
    case "rejected":
    case "cancelled":
      return "bg-warning-subtle text-warning border-warning/30";
    default:
      return "bg-elevated text-fg-muted border-line";
  }
}

export interface SessionUploadQueueProps {
  worldId?: string | null;
  onSessionCreated?: (sessionId: string) => void;
  onReconstructionStarted?: (sessionId: string, jobId: string) => void;
  concurrency?: number;
}

export default function SessionUploadQueue({
  worldId,
  onSessionCreated,
  onReconstructionStarted,
  concurrency = DEFAULT_UPLOAD_CONCURRENCY,
}: SessionUploadQueueProps) {
  const photosRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);

  const [dragging, setDragging] = useState(false);
  const [items, setItems] = useState<UploadQueueItem[]>([]);
  const itemsRef = useRef<UploadQueueItem[]>([]);

  const [sessionId, setSessionId] = useState<string | null>(null);
  const sessionIdRef = useRef<string | null>(null);

  useEffect(() => {
    itemsRef.current = items;
  }, [items]);

  useEffect(() => {
    sessionIdRef.current = sessionId;
  }, [sessionId]);

  const [sessionError, setSessionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [filter, setFilter] = useState<FilterTab>("all");
  const [page, setPage] = useState(0);
  const [startingRecon, setStartingRecon] = useState(false);
  const [reconStatus, setReconStatus] = useState<{ jobId: string } | null>(null);
  const [reconError, setReconError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const runningRef = useRef(false);

  const summary = useMemo(() => summarizeQueue(items), [items]);

  // Warn before closing/reloading tab while uploads are actively in flight.
  useEffect(() => {
    if (!summary.isActive) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [summary.isActive]);

  const ensureSession = useCallback(async (): Promise<string> => {
    if (sessionIdRef.current) return sessionIdRef.current;
    const stamp = new Date().toISOString().slice(0, 16).replace("T", " ");
    const res = await createSession({
      name: worldId ? `Capture for ${worldId} (${stamp})` : `Photo Capture ${stamp}`,
    });
    sessionIdRef.current = res.id;
    setSessionId(res.id);
    onSessionCreated?.(res.id);
    return res.id;
  }, [worldId, onSessionCreated]);

  const processQueued = useCallback(
    async (queueSnapshot?: UploadQueueItem[]) => {
      if (runningRef.current) return;
      const targetItems = queueSnapshot ?? itemsRef.current;
      if (!targetItems.some((i) => i.status === "queued")) return;

      runningRef.current = true;
      setSessionError(null);
      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const sid = await ensureSession();
        if (controller.signal.aborted) return;

        await runBoundedUploadQueue(
          targetItems,
          (file, signal) => uploadEvidence(file, sid, { signal }),
          {
            onStart: (id) => {
              setItems((prev) =>
                prev.map((it) =>
                  it.id === id
                    ? { ...it, status: "uploading", reason: null, attempts: it.attempts + 1 }
                    : it,
                ),
              );
            },
            onSuccess: (id, result) => {
              setItems((prev) =>
                prev.map((it) =>
                  it.id === id
                    ? {
                        ...it,
                        status: "accepted",
                        reason: result.deduplicated ? "Already stored in this session (deduplicated)." : null,
                        retryable: false,
                        evidenceId: result.evidence_id,
                        uploadId: result.upload_id,
                        jobId: result.job_id,
                        deduplicated: Boolean(result.deduplicated),
                      }
                    : it,
                ),
              );
            },
            onFailure: (id, info) => {
              setItems((prev) =>
                prev.map((it) =>
                  it.id === id
                    ? {
                        ...it,
                        status: info.terminalStatus,
                        reason: info.reason,
                        retryable: info.retryable,
                      }
                    : it,
                ),
              );
            },
            onCancel: (id) => {
              setItems((prev) =>
                prev.map((it) =>
                  it.id === id
                    ? { ...it, status: "cancelled", reason: "Cancelled by user.", retryable: true }
                    : it,
                ),
              );
            },
          },
          { concurrency, signal: controller.signal },
        );
      } catch (err) {
        const msg = isApiError(err) ? err.describe() : err instanceof Error ? err.message : String(err);
        setSessionError(`Could not initialize upload session: ${msg}`);
      } finally {
        runningRef.current = false;
        abortRef.current = null;
      }
    },
    [concurrency, ensureSession],
  );

  const addPickedFiles = useCallback(
    (picked: File[]) => {
      if (picked.length === 0) return;
      setSessionError(null);
      const { next, skippedDuplicates } = enqueueFiles(itemsRef.current, picked);
      itemsRef.current = next;
      setItems(next);
      setNotice(
        skippedDuplicates > 0
          ? `${skippedDuplicates} duplicate file${skippedDuplicates === 1 ? "" : "s"} skipped (already in queue).`
          : null,
      );
      void processQueued(next);
    },
    [processQueued],
  );

  const onDrop = useCallback(
    async (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      try {
        addPickedFiles(await filesFromDrop(e.dataTransfer));
      } catch (err) {
        setSessionError(err instanceof Error ? err.message : String(err));
      }
    },
    [addPickedFiles],
  );

  const onPick = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const files = Array.from(e.target.files ?? []);
      e.target.value = "";
      addPickedFiles(files);
    },
    [addPickedFiles],
  );

  const handleCancel = () => {
    abortRef.current?.abort();
    setItems((prev) => {
      const next = markCancelledItems(prev);
      itemsRef.current = next;
      return next;
    });
  };

  const handleRetryFailed = () => {
    const next = markRetryItems(itemsRef.current);
    itemsRef.current = next;
    setItems(next);
    setNotice(null);
    void processQueued(next);
  };

  const handleStartReconstruction = async () => {
    if (!sessionId || summary.accepted === 0 || startingRecon) return;
    setStartingRecon(true);
    setReconError(null);
    try {
      const res = await reconstructSession(sessionId);
      setReconStatus({ jobId: res.job_id });
      onReconstructionStarted?.(sessionId, res.job_id);
    } catch (err) {
      setReconError(isApiError(err) ? err.describe() : err instanceof Error ? err.message : String(err));
    } finally {
      setStartingRecon(false);
    }
  };

  const filteredItems = useMemo(() => {
    return items.filter((it) => {
      if (filter === "all") return true;
      if (filter === "failed") return it.status === "failed" || it.status === "cancelled";
      if (filter === "rejected") return it.status === "rejected";
      if (filter === "accepted") return it.status === "accepted";
      return it.status === "queued" || it.status === "uploading";
    });
  }, [items, filter]);

  const totalPages = Math.max(1, Math.ceil(filteredItems.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const visibleItems = useMemo(
    () => filteredItems.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE),
    [filteredItems, safePage],
  );

  return (
    <div className="w-full space-y-4" data-testid="session-upload-queue">
      {/* Dropzone */}
      <div
        role="group"
        aria-label="Select or drop photos for capture session"
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          "rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors",
          dragging
            ? "border-accent bg-accent-subtle"
            : "border-line bg-surface/60 hover:border-line-strong",
        )}
      >
        <UploadCloud className="mx-auto h-9 w-9 text-accent" aria-hidden />
        <p className="mt-2.5 text-base font-semibold text-fg">
          Drop photos or folders here to upload to a capture session
        </p>
        <p className="mx-auto mt-1 max-w-lg text-xs text-fg-muted">
          Uploads up to {concurrency} files concurrently into one session without auto-launching reconstruction.
          Up to 2,000 files per session (1 GiB max per file).
        </p>
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            onClick={() => photosRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-primary-hover cursor-pointer"
          >
            <ImagePlus className="h-4 w-4" aria-hidden /> Select photos / video
          </button>
          <button
            type="button"
            onClick={() => folderRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-fg hover:bg-hover cursor-pointer"
          >
            <FolderUp className="h-4 w-4" aria-hidden /> Upload folder
          </button>
        </div>
      </div>

      <input
        ref={photosRef}
        type="file"
        accept="image/*,video/*"
        multiple
        hidden
        onChange={onPick}
        data-testid="capture-photo-input"
      />
      <input
        ref={folderRef}
        type="file"
        multiple
        hidden
        onChange={onPick}
        data-testid="capture-folder-input"
        {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
      />

      {sessionError && (
        <div role="alert" className="rounded-lg border border-error/40 bg-error-subtle px-3 py-2 text-xs text-error">
          {sessionError}
        </div>
      )}

      {notice && (
        <div role="status" className="rounded-lg border border-info/30 bg-info-subtle px-3 py-2 text-xs text-info">
          {notice}
        </div>
      )}

      {/* Queue Summary & Controls */}
      {items.length > 0 && (
        <div className="rounded-xl border border-line bg-surface p-4 space-y-3" data-testid="upload-queue-panel">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-sm font-semibold text-fg" data-testid="upload-queue-summary">
                {summary.total} file{summary.total === 1 ? "" : "s"} &middot; {summary.accepted} accepted
                {summary.accepted > 0 && ` · ${summary.uniqueEvidenceCount} unique evidence`}
                {summary.deduplicated > 0 && ` · ${summary.deduplicated} deduplicated`}
                {summary.failed > 0 && ` · ${summary.failed} failed`}
                {summary.rejected > 0 && ` · ${summary.rejected} rejected`}
                {summary.cancelled > 0 && ` · ${summary.cancelled} cancelled`}
              </div>
              <div className="text-[11px] text-fg-muted">
                {formatBytes(summary.acceptedBytes)} / {formatBytes(summary.uploadableBytes)} uploaded ({summary.percent}%)
                {sessionId && (
                  <span className="ml-2 font-mono text-fg-subtle">Session: {sessionId}</span>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {summary.isActive && (
                <button
                  type="button"
                  onClick={handleCancel}
                  data-testid="cancel-uploads-btn"
                  className="inline-flex items-center gap-1.5 rounded-md border border-warning/40 bg-warning-subtle px-3 py-1.5 text-xs font-medium text-warning hover:opacity-90 cursor-pointer"
                >
                  <XCircle className="h-3.5 w-3.5" aria-hidden /> Cancel uploads
                </button>
              )}
              {!summary.isActive && summary.hasRetryable && (
                <button
                  type="button"
                  onClick={handleRetryFailed}
                  data-testid="retry-failed-btn"
                  className="inline-flex items-center gap-1.5 rounded-md border border-accent-border bg-accent-subtle px-3 py-1.5 text-xs font-medium text-accent hover:opacity-90 cursor-pointer"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden /> Retry failed ({summary.failed + summary.cancelled})
                </button>
              )}
              {!summary.isActive && sessionId && summary.accepted > 0 && (
                <>
                  <Link
                    href={`/sessions/${sessionId}`}
                    className="inline-flex items-center gap-1 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-fg hover:bg-hover"
                  >
                    View Session <ArrowRight className="h-3.5 w-3.5" aria-hidden />
                  </Link>
                  <button
                    type="button"
                    onClick={handleStartReconstruction}
                    disabled={startingRecon}
                    data-testid="start-reconstruction-btn"
                    className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-primary-hover disabled:opacity-50 cursor-pointer"
                  >
                    {startingRecon ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
                    ) : (
                      <Play className="h-3.5 w-3.5" aria-hidden />
                    )}
                    Start Reconstruction
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Progress Bar */}
          <div
            role="progressbar"
            aria-label="Aggregate upload progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={summary.percent}
            className="h-2 w-full overflow-hidden rounded-full bg-elevated"
          >
            <div
              className="h-full bg-accent transition-all duration-150"
              style={{ width: `${summary.percent}%` }}
            />
          </div>

          {reconStatus && (
            <div role="status" className="rounded-lg border border-success/30 bg-success-subtle px-3 py-2 text-xs text-success">
              Reconstruction job queued: <span className="font-mono">{reconStatus.jobId}</span>
            </div>
          )}
          {reconError && (
            <div role="alert" className="rounded-lg border border-error/40 bg-error-subtle px-3 py-2 text-xs text-error">
              Reconstruction was not started: {reconError}
            </div>
          )}

          {/* Filter Tabs */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line-subtle pb-2">
            <div className="flex flex-wrap gap-1" role="tablist" aria-label="Filter upload queue">
              {(
                [
                  { id: "all", label: `All (${summary.total})` },
                  { id: "failed", label: `Failed (${summary.failed + summary.cancelled})` },
                  { id: "rejected", label: `Rejected (${summary.rejected})` },
                  { id: "accepted", label: `Accepted (${summary.accepted})` },
                  { id: "pending", label: `Active (${summary.queued + summary.uploading})` },
                ] as const
              ).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={filter === t.id}
                  onClick={() => {
                    setFilter(t.id);
                    setPage(0);
                  }}
                  className={cn(
                    "rounded px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer",
                    filter === t.id
                      ? "bg-accent-subtle text-accent border border-accent-border"
                      : "text-fg-muted hover:text-fg",
                  )}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {totalPages > 1 && (
              <div className="flex items-center gap-2 text-[11px] text-fg-muted">
                <button
                  type="button"
                  disabled={safePage === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  className="rounded border border-line px-2 py-0.5 disabled:opacity-40 cursor-pointer"
                >
                  Prev
                </button>
                <span>
                  Page {safePage + 1} / {totalPages}
                </span>
                <button
                  type="button"
                  disabled={safePage >= totalPages - 1}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  className="rounded border border-line px-2 py-0.5 disabled:opacity-40 cursor-pointer"
                >
                  Next
                </button>
              </div>
            )}
          </div>

          {/* Paginated File List */}
          <ul className="divide-y divide-line-subtle max-h-80 overflow-y-auto" data-testid="upload-queue-list">
            {visibleItems.map((item) => (
              <li
                key={item.id}
                data-testid={`upload-item-${item.name}`}
                className="flex items-center justify-between gap-3 py-2 text-xs"
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  <QueueThumbnail file={item.file} />
                  <div className="min-w-0">
                    <div className="truncate font-medium text-fg">{item.name}</div>
                    <div className="truncate text-[11px] text-fg-muted">
                      {formatBytes(item.size)}
                      {item.evidenceId && <span className="ml-1.5 font-mono text-fg-subtle">{item.evidenceId}</span>}
                      {item.reason && <span className="ml-1.5 text-warning">{item.reason}</span>}
                    </div>
                  </div>
                </div>

                <span
                  className={cn(
                    "inline-flex shrink-0 items-center gap-1 rounded border px-2 py-0.5 text-[10px] font-medium uppercase",
                    statusBadgeClass(item.status),
                  )}
                >
                  {item.status === "uploading" && <Loader2 className="h-3 w-3 animate-spin" aria-hidden />}
                  {item.status === "accepted" && <CheckCircle2 className="h-3 w-3" aria-hidden />}
                  {(item.status === "failed" || item.status === "rejected") && (
                    <AlertCircle className="h-3 w-3" aria-hidden />
                  )}
                  {item.status === "accepted" && item.deduplicated ? "accepted · deduplicated" : item.status}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/** Renders a bounded object-URL thumbnail only while mounted in the visible page, revoking on unmount. */
function QueueThumbnail({ file }: { file: File }) {
  const imgRef = useRef<HTMLImageElement>(null);
  const showImage = isImageFile(file) && file.size > 0;

  useEffect(() => {
    if (!showImage || !imgRef.current) return;
    const url = URL.createObjectURL(file);
    imgRef.current.src = url;
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file, showImage]);

  if (!showImage) {
    return (
      <div className="grid h-8 w-8 shrink-0 place-items-center rounded border border-line bg-elevated text-fg-subtle">
        <ImagePlus className="h-3.5 w-3.5" aria-hidden />
      </div>
    );
  }

  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      ref={imgRef}
      alt=""
      className="h-8 w-8 shrink-0 rounded border border-line bg-elevated object-cover"
    />
  );
}
