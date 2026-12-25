"use client";

import React, { useCallback, useRef, useState } from "react";
import { Camera, FolderUp, ImagePlus, Loader2, UploadCloud } from "lucide-react";
import {
  createReconstruction,
  createReconstructionFromPath,
  isApiError,
  type CreateReconstructionResult,
} from "@/lib/api";
import { cn } from "@/lib/utils";

import {
  isSupportedMediaFile,
  summarizeMediaUpload,
} from "@/lib/reconstruct/upload-files";

/** Read dropped files, descending into dropped folders where the browser exposes them. */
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
      // readEntries returns batches; keep reading until it returns an empty one
      for (;;) {
        const batch = await new Promise<FileSystemEntry[]>((res, rej) => reader.readEntries(res, rej));
        if (batch.length === 0) break;
        for (const child of batch) await walk(child);
      }
    }
  };
  for (const e of entries) await walk(e);
  return out;
}

export interface PhotoDropZoneProps {
  /** Given: the photos join this world and rebuild it. Omitted: a new world is created. */
  worldId?: string | null;
  onCreated: (result: CreateReconstructionResult) => void;
  onFiles?: (picked: File[]) => void;
  /** Smaller layout for use beside an existing model. */
  compact?: boolean;
  /** Only the import-from-this-computer path (the page already has its own file picker). */
  pathOnly?: boolean;
  className?: string;
}

const EVIDENCE_CLASS_OPTIONS = [
  { value: "", label: "Ordinary photographs" },
  { value: "floor_plan", label: "Floor plans / layouts" },
  { value: "render", label: "Renders / CGI (visual reference only)" },
  { value: "infographic", label: "Infographics / diagrams" },
  { value: "historical_photo", label: "Historical photographs" },
] as const;

export default function PhotoDropZone({ worldId, onCreated, onFiles, compact = false, pathOnly = false, className }: PhotoDropZoneProps) {
  const photosRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const cameraRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const [evidenceClass, setEvidenceClass] = useState<string>("");
  const [localPath, setLocalPath] = useState<string>("");

  const submit = useCallback(
    async (picked: File[]) => {
      const media = picked.filter(isSupportedMediaFile);
      const skipped = picked.length - media.length;
      setError(null);
      setNotes([]);
      if (media.length === 0) {
        setError(
          picked.length === 0
            ? "No files were selected."
            : "None of those files look like supported photos or videos. Drop photographs (JPEG, PNG, HEIC, WebP, TIFF) or videos (MP4, MOV, WebM).",
        );
        return;
      }
      if (onFiles) {
        onFiles(media);
        return;
      }
      const summary = summarizeMediaUpload(media);
      setBusy(summary.busyLabel);
      try {
        const result = await createReconstruction(media, {
          worldId: worldId ?? null,
          evidenceClass: evidenceClass || null,
        });
        const problems = [
          ...(skipped > 0 ? [`${skipped} unsupported file${skipped === 1 ? "" : "s"} skipped`] : []),
          ...result.rejected.map((r) => `${r.name}: ${r.reason}`),
        ];
        if (problems.length > 0) setNotes(problems);
        onCreated(result);
      } catch (err) {
        if (isApiError(err) && err.details && typeof err.details === "object") {
          const d = err.details as { message?: string; rejected?: { name: string; reason: string }[] };
          setError(d.message ?? err.message);
          if (d.rejected?.length) setNotes(d.rejected.map((r) => `${r.name}: ${r.reason}`));
        } else {
          setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        setBusy(null);
      }
    },
    [worldId, evidenceClass, onCreated, onFiles],
  );

  const submitFromPath = useCallback(async () => {
    const trimmed = localPath.trim();
    if (!trimmed || busy) return;
    setError(null);
    setNotes([]);
    setBusy("Importing media from local path…");
    try {
      const result = await createReconstructionFromPath(trimmed, {
        worldId: worldId ?? null,
        evidenceClass: evidenceClass || null,
      });
      if (result.rejected.length > 0) {
        setNotes(result.rejected.map((r) => `${r.name}: ${r.reason}`));
      }
      onCreated(result);
    } catch (err) {
      if (isApiError(err) && err.details && typeof err.details === "object") {
        const d = err.details as { message?: string; detail?: string; rejected?: { name: string; reason: string }[] };
        setError(d.message ?? d.detail ?? err.message);
        if (d.rejected?.length) setNotes(d.rejected.map((r) => `${r.name}: ${r.reason}`));
      } else {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setBusy(null);
    }
  }, [busy, evidenceClass, localPath, onCreated, worldId]);

  const onDrop = useCallback(
    async (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      if (busy) return;
      try {
        await submit(await filesFromDrop(e.dataTransfer));
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [busy, submit],
  );

  const onPick = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const files = Array.from(e.target.files ?? []);
      e.target.value = ""; // allow re-selecting the same files
      void submit(files);
    },
    [submit],
  );

  const refining = Boolean(worldId);

  return (
    <div className={cn("w-full", className)}>
      {pathOnly && busy && <p role="status" aria-live="polite">{busy}</p>}
      {!pathOnly && (
      <div
        role="group"
        aria-label={refining ? "Add more evidence to this world" : "Create a reconstruction from photos"}
        onDragOver={(e) => {
          e.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          "relative rounded-xl border-2 border-dashed text-center transition-colors",
          compact ? "px-4 py-5" : "px-6 py-12",
          dragging ? "border-[var(--accent)] bg-[var(--accent)]/10" : "border-[var(--border)] bg-[var(--bg-base)] hover:border-[var(--text-tertiary)]",
        )}
      >
        {busy ? (
          <div className="flex flex-col items-center gap-3" role="status" aria-live="polite">
            <Loader2 className="h-7 w-7 animate-spin text-[var(--accent)]" />
            <p className="text-sm text-fg">{busy}</p>
          </div>
        ) : (
          <>
            <UploadCloud className={cn("mx-auto text-[var(--accent)]", compact ? "h-6 w-6" : "h-10 w-10")} aria-hidden />
            <p className={cn("mt-3 font-semibold text-fg", compact ? "text-sm" : "text-lg")}>
              {refining ? "Drop more photos or video to improve this model" : "Drop photos or video here to build a model"}
            </p>
            {!compact && (
              <p className="mx-auto mt-1 max-w-md text-xs text-fg-muted">
                One photograph gives a rough model; videos automatically extract sharp keyframes.
                More views from different positions make it better.
              </p>
            )}
            <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => photosRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-md bg-[var(--primary)] px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-[var(--primary-hover)]"
              >
                <ImagePlus className="h-4 w-4" aria-hidden /> Select photos / video
              </button>
              <button
                type="button"
                onClick={() => folderRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-fg hover:bg-elevated"
              >
                <FolderUp className="h-4 w-4" aria-hidden /> Upload folder
              </button>
              <button
                type="button"
                onClick={() => cameraRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-fg hover:bg-elevated"
              >
                <Camera className="h-4 w-4" aria-hidden /> Take photo
              </button>
            </div>
            {!compact && (
              <details className="mx-auto mt-4 max-w-xs text-left text-[11px] text-fg-muted">
                <summary className="cursor-pointer select-none text-center hover:text-fg">
                  Not ordinary photographs?
                </summary>
                <label className="mt-2 block">
                  <span className="mb-1 block">These files are:</span>
                  <select
                    value={evidenceClass}
                    onChange={(e) => setEvidenceClass(e.target.value)}
                    className="w-full rounded border border-[var(--border)] bg-[var(--bg-base)] px-2 py-1 text-xs text-fg"
                  >
                    {EVIDENCE_CLASS_OPTIONS.map((o) => (
                      <option key={o.value} value={o.value}>
                        {o.label}
                      </option>
                    ))}
                  </select>
                  <span className="mt-1 block">
                    Non-photographs are kept as context and never mixed into observed geometry.
                  </span>
                </label>
              </details>
            )}
          </>
        )}
      </div>
      )}

      <input ref={photosRef} type="file" accept="image/*,video/*" multiple hidden onChange={onPick} data-testid="photo-input" />
      <input
        ref={folderRef}
        type="file"
        multiple
        hidden
        onChange={onPick}
        data-testid="folder-input"
        // non-standard but widely supported directory picker
        {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
      />
      <input
        ref={cameraRef}
        type="file"
        accept="image/*"
        capture="environment"
        hidden
        onChange={onPick}
        data-testid="camera-input"
      />

      {!compact && (
        <details className="mt-3 rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-fg-muted">
          <summary className="cursor-pointer select-none font-medium text-fg">
            Import a folder or video from this computer
          </summary>
          <div className="mt-2.5 flex flex-col gap-2 sm:flex-row sm:items-center">
            <input
              type="text"
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void submitFromPath();
                }
              }}
              placeholder="C:\captures\room or /path/to/folder"
              aria-label="Local folder or media file path"
              data-testid="local-path-input"
              disabled={Boolean(busy)}
              className="flex-1 rounded border border-[var(--border)] bg-[var(--bg-base)] px-2.5 py-1.5 text-xs text-fg placeholder:text-fg-muted focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
            />
            <button
              type="button"
              onClick={() => void submitFromPath()}
              disabled={Boolean(busy) || !localPath.trim()}
              data-testid="local-path-submit"
              className="shrink-0 rounded-md bg-[var(--primary)] px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-[var(--primary-hover)] disabled:opacity-50"
            >
              Import path
            </button>
          </div>
          <p className="mt-1.5 text-[11px] text-fg-muted">
            The local API reads the folder or video directly from disk without browser upload overhead.
          </p>
        </details>
      )}

      {error && (
        <div role="alert" className="mt-3 rounded-md border border-error/40 bg-error-subtle px-3 py-2 text-xs text-error">
          {error}
        </div>
      )}
      {notes.length > 0 && (
        <ul className="mt-2 space-y-0.5 rounded-md border border-warning/30 bg-warning-subtle px-3 py-2 text-[11px] text-warning">
          {notes.slice(0, 6).map((n) => (
            <li key={n}>{n}</li>
          ))}
          {notes.length > 6 && <li>…and {notes.length - 6} more</li>}
        </ul>
      )}
    </div>
  );
}
