"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowRight, Camera, CheckCircle2, Clock, Layers, RefreshCw, Sparkles } from "lucide-react";
import PageHeader from "@/components/ui/PageHeader";
import { cn } from "@/lib/utils";
import { StateBlock } from "@/components/ui/StateBlock";
import SessionUploadQueue from "@/components/capture/SessionUploadQueue";
import { CaptureRequestCard } from "@/components/capture/CaptureRequestCard";
import {
  listCaptureRequests,
  updateCaptureRequestStatus,
  type CaptureRequestItem,
} from "@/lib/api/capture-requests";
import {
  filterRequestsByStatus,
  sortRequestsByGain,
} from "@/lib/studio/capture-requests-model";
import { listSessions, type SessionRow } from "@/lib/api";

export default function CapturePage() {
  return <CapturePageInner />;
}

function CapturePageInner() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const worldIdParam = searchParams.get("world") || "";

  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [worldId, setWorldId] = useState<string>(worldIdParam);
  const [statusFilter, setStatusFilter] = useState<"open" | "satisfied" | "dismissed">("open");
  const [reloadTick, setReloadTick] = useState(0);
  const loadKey = `${worldId}:${reloadTick}`;
  const [requestsLoaded, setRequestsLoaded] = useState<{ key: string; items: CaptureRequestItem[] }>({
    key: "",
    items: [],
  });
  const [sessionsLoaded, setSessionsLoaded] = useState<{ key: string; items: SessionRow[] }>({
    key: "",
    items: [],
  });
  const requests = worldId ? requestsLoaded.items : [];
  const sessions = sessionsLoaded.items;
  const loadingRequests = !!worldId && requestsLoaded.key !== loadKey;

  useEffect(() => {
    let cancelled = false;
    if (worldId) {
      listCaptureRequests(worldId)
        .then((res) => res.items || [])
        .catch(() => [] as CaptureRequestItem[])
        .then((items) => {
          if (!cancelled) setRequestsLoaded({ key: loadKey, items });
        });
    }
    listSessions({ worldId: worldId || undefined })
      .then((res) => res.rows || [])
      .catch(() => [] as SessionRow[])
      .then((items) => {
        if (!cancelled) setSessionsLoaded({ key: loadKey, items });
      });
    return () => {
      cancelled = true;
    };
  }, [worldId, loadKey]);

  const handleDismiss = async (requestId: string) => {
    if (!worldId) return;
    try {
      await updateCaptureRequestStatus(worldId, requestId, "dismissed");
      setReloadTick((t) => t + 1);
    } catch (err) {
      console.error("Failed to dismiss request", err);
    }
  };

  const handleSatisfy = async (requestId: string) => {
    if (!worldId) return;
    try {
      await updateCaptureRequestStatus(worldId, requestId, "satisfied");
      setReloadTick((t) => t + 1);
    } catch (err) {
      console.error("Failed to mark satisfied", err);
    }
  };

  const filteredRequests = sortRequestsByGain(filterRequestsByStatus(requests, statusFilter));

  return (
    <div className="flex h-full w-full flex-col overflow-y-auto bg-base p-6 text-fg">
      <PageHeader title="Capture" />
      <p className="mt-1 text-xs text-fg-muted">
        Capture a place, see what it shows, and work with the world.
      </p>

      {/* Three visible steps: 1 Choose world -> 2 Add photos -> 3 Process */}
      <div className="mt-6 flex items-center gap-1">
        {[1, 2, 3].map((n) => (
          <div
            key={n}
            className={cn(
              "flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold transition-colors",
              step === n
                ? "bg-primary text-on-primary"
                : n < step
                ? "bg-elevated text-fg-muted"
                : "border border-line-subtle text-fg-muted",
            )}
          >
            <span>{n}</span>
            <span>{n === 1 ? "Choose world" : n === 2 ? "Add photos" : "Process"}</span>
          </div>
        ))}
      </div>

      {/* Step 1: Choose world (or new) */}
      {step === 1 && (
        <div className="mt-6 flex flex-wrap items-center justify-between gap-4 rounded-xl border border-line-subtle bg-surface/60 p-4">
          <div className="flex items-center gap-3">
            <Layers className="h-5 w-5 text-info" />
            <div>
              <div className="text-xs font-semibold text-fg-muted">Target world</div>
              <div className="text-sm font-mono text-fg">
                {worldId ? worldId : "No specific world selected (new world)"}
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {worldId ? (
              <>
                <button
                  onClick={() => router.push(`/worlds/${worldId}`)}
                  className="flex items-center gap-1.5 rounded-lg border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-fg hover:bg-line transition-colors"
                >
                  <span>Open in 3D Studio</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => setStep(2)}
                  className="rounded-lg bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-primary-hover"
                >
                  Add photos
                </button>
              </>
            ) : (
              <>
                <button
                  onClick={() => router.push("/worlds")}
                  className="rounded-lg border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-fg hover:bg-line transition-colors"
                >
                  Choose Existing World
                </button>
                <button
                  onClick={() => setStep(2)}
                  className="rounded-lg bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-primary-hover"
                >
                  Start new capture
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {/* Step 2: Add photos */}
      {step === 2 && (
        <div className="mt-6">
          {!worldId ? (
            <StateBlock kind="empty" title="No world selected" reason="Select a world in step 1 before adding photos." />
          ) : (
            <>
              <div className="flex items-center justify-between pb-4">
                <div className="flex items-center gap-2">
                  <span className="text-xs text-fg-muted">Status filter:</span>
                  {(["open", "satisfied", "dismissed"] as const).map((s) => (
                    <button
                      key={s}
                      onClick={() => setStatusFilter(s)}
                      className={`rounded-lg px-2.5 py-1 text-xs capitalize transition-colors ${
                        statusFilter === s
                          ? "bg-info-subtle text-info font-semibold border border-info/40"
                          : "bg-elevated/60 text-fg-muted hover:bg-elevated hover:text-fg"
                      }`}
                    >
                      {s}
                    </button>
                  ))}
                </div>
                {worldId && (
                  <button
                    onClick={() => setReloadTick((t) => t + 1)}
                    className="flex items-center gap-1.5 text-xs text-fg-muted hover:text-fg"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${loadingRequests ? "animate-spin" : ""}`} />
                    <span>Refresh</span>
                  </button>
                )}
              </div>

              {filteredRequests.length === 0 ? (
                <div className="rounded-xl border border-dashed border-line-subtle p-8 text-center">
                  <CheckCircle2 className="mx-auto h-8 w-8 text-success" />
                  <h3 className="mt-2 text-sm font-semibold text-fg">No {statusFilter} capture requests</h3>
                  <p className="mt-1 text-xs text-fg-muted">
                    {statusFilter === "open"
                      ? "All structural surfaces currently have sufficient coverage."
                      : `No requests with status ${statusFilter}.`}
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
                  {filteredRequests.map((req) => (
                    <CaptureRequestCard
                      key={req.id}
                      request={req}
                      onAddPhoto={() => setStep(2)}
                      onDismiss={handleDismiss}
                      onSatisfy={handleSatisfy}
                    />
                  ))}
                </div>
              )}

              <div className="mt-6 flex flex-col items-center">
                <h3 className="text-base font-semibold text-fg">Upload photographs</h3>
                <p className="mt-1 text-xs text-fg-muted">
                  Files upload in bounded concurrent batches and are preserved per-file. Start reconstruction
                  explicitly once your capture set is complete.
                </p>
                <SessionUploadQueue
                  worldId={worldId || undefined}
                  onSessionCreated={() => setReloadTick((t) => t + 1)}
                  onReconstructionStarted={() => {
                    if (worldId) {
                      router.push(`/worlds/${worldId}`);
                      setStep(3);
                    }
                  }}
                />
              </div>
            </>
          )}
        </div>
      )}

      {/* Step 3: Process */}
      {step === 3 && (
        <div className="mt-6">
          {!worldId ? (
            <StateBlock kind="empty" title="No world selected" />
          ) : (
            <div className="rounded-xl border border-line-subtle bg-surface/60 p-4">
              <div className="flex items-center gap-2 mb-3">
                <Clock className="h-5 w-5 text-info" />
                <h3 className="text-base font-semibold text-fg">Processing</h3>
              </div>
              <p className="text-sm text-fg-muted">
                Your capture is being processed. Leaving this page does not stop the job.
              </p>
              <Link
                href={`/worlds/${worldId}`}
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-primary-hover"
              >
                <span>Open when ready</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
