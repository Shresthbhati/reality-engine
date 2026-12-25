"use client";

import { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  Camera,
  Layers,
  Sparkles,
  ArrowRight,
  RefreshCw,
  CheckCircle2,
  Clock,
  History,
} from "lucide-react";
import PageHeader from "@/components/ui/PageHeader";
import SessionUploadQueue from "@/components/capture/SessionUploadQueue";
import PhotoDropZone from "@/components/reconstruct/PhotoDropZone";
import { stageLabel } from "@/lib/reconstruct/flow-model";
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
import StateBlock from "@/components/ui/StateBlock";
import JobStages from "@/components/reconstruct/JobStages";
import ReadinessPanel from "@/components/reconstruct/ReadinessPanel";
import { isApiError, listSessions, type SessionRow } from "@/lib/api";
import { apiGet } from "@/lib/api/client";
import { listEvidenceQuality } from "@/lib/api/evidence-quality";
import { useApi } from "@/lib/api/hooks";
import type { JobDto } from "@/lib/api/types";

const say = (e: unknown) => (isApiError(e) ? e.describe() : e instanceof Error ? e.message : String(e));

export default function CapturePage() {
  return (
    <Suspense>
      <CapturePageInner />
    </Suspense>
  );
}

function CapturePageInner() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const worldIdParam = searchParams.get("world") || "";

  const [worldId, setWorldId] = useState<string>(worldIdParam);
  const [showReadiness, setShowReadiness] = useState(false);
  const [statusFilter, setStatusFilter] = useState<"open" | "satisfied" | "dismissed">("open");
  const [activeTab, setActiveTab] = useState<"requests" | "upload" | "sessions">(worldIdParam ? "requests" : "upload");
  const requestsRead = useApi(
    async () => (worldId ? ((await listCaptureRequests(worldId)).items ?? []) : []),
    [worldId],
  );
  const sessionsRead = useApi(async () => (await listSessions({ worldId: worldId || undefined })).rows ?? [], [worldId]);
  const requests: CaptureRequestItem[] = (worldId && requestsRead.data) || [];
  const sessions: SessionRow[] = sessionsRead.data ?? [];
  const loadingRequests = !!worldId && requestsRead.isLoading;

  // The server is the memory of what is running, so leaving the page and coming back finds the same job.
  const jobsRead = useApi(async () => (await apiGet<{ items: JobDto[] }>("/api/jobs")).items, []);
  const running = (jobsRead.data ?? []).flatMap((job) => {
    const session = job.entity_type === "session" && (job.status === "queued" || job.status === "running") ? sessions.find((s) => s.id === job.entity_id) : undefined;
    return session ? [{ job, session }] : [];
  });
  const refetchJobs = jobsRead.refetch;
  useEffect(() => {
    const timer = setInterval(refetchJobs, 5000);
    return () => clearInterval(timer);
  }, [refetchJobs]);

  // Photos with something wrong, each shown with its worst problem only.
  const qualityRead = useApi(async () => (await listEvidenceQuality()).items, []);
  const problems = (qualityRead.data ?? []).flatMap((photo) => {
    if (!sessions.some((s) => s.id === photo.session_id)) return [];
    const worst = photo.checks.find((c) => c.status === "fail") ?? photo.checks.find((c) => c.status === "warn");
    return worst ? [{ photo, worst }] : [];
  });

  const [actionError, setActionError] = useState<string | null>(null);

  const handleDismiss = async (requestId: string) => {
    if (!worldId) return;
    setActionError(null);
    try {
      await updateCaptureRequestStatus(worldId, requestId, "dismissed");
      requestsRead.refetch();
    } catch (err) {
      setActionError(`The request was not dismissed. ${say(err)}`);
    }
  };

  const handleSatisfy = async (requestId: string) => {
    if (!worldId) return;
    setActionError(null);
    try {
      await updateCaptureRequestStatus(worldId, requestId, "satisfied");
      requestsRead.refetch();
    } catch (err) {
      setActionError(`The request was not marked satisfied. ${say(err)}`);
    }
  };

  const filteredRequests = sortRequestsByGain(filterRequestsByStatus(requests, statusFilter));

  return (
    <div className="flex h-full w-full flex-col overflow-y-auto bg-base p-6 text-fg">
      <PageHeader title="Capture & Guidance" />
      <p className="mt-1 text-xs text-fg-muted">
        Manage photo capture sessions, fulfill intelligent capture requests, and update existing world models incrementally.
      </p>

      {/* World Context Bar */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-xl border border-line-subtle bg-surface/60 p-4">
        <div className="flex items-center gap-3">
          <Layers className="h-5 w-5 text-info" />
          <div>
            <div className="text-xs font-semibold text-fg-muted">Active Target World</div>
            <div className="text-sm font-mono text-fg">
              {worldId ? worldId : "No specific world selected (Creating new world)"}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {worldId ? (
            <button
              onClick={() => router.push(`/worlds/${worldId}`)}
              className="flex items-center gap-1.5 rounded-lg border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-fg hover:bg-line transition-colors"
            >
              <span>Open in 3D Studio</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          ) : (
            <button
              onClick={() => router.push("/worlds")}
              className="rounded-lg border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-fg hover:bg-line transition-colors"
            >
              Choose Existing World
            </button>
          )}
        </div>
      </div>

      {/* Three steps */}
      <ol aria-label="Capture steps" className="mt-4 flex flex-wrap gap-4 text-xs">
        {["Choose world", "Add photos", "Process"].map((label, i) => {
          const now = running.length > 0 ? 2 : activeTab === "upload" || worldId ? 1 : 0;
          return (
            <li key={label} aria-current={now === i ? "step" : undefined} className={now === i ? "font-semibold text-info" : "text-fg-muted"}>
              {i + 1}. {label}
            </li>
          );
        })}
      </ol>

      {jobsRead.error && <StateBlock className="mt-4" kind="error" title="Could not check for running jobs" reason={say(jobsRead.error)} action={{ label: "Retry", onClick: jobsRead.refetch }} />}
      {running.map(({ job, session }) => (
        <section key={job.id} data-testid="running-job" aria-label={`Processing ${session.name || session.id}`} className="mt-4 rounded-xl border border-line-subtle bg-surface/60 p-4 text-xs">
          <p className="font-semibold text-fg">
            Processing {session.name || session.id} · {job.status}
            {job.stage ? ` · ${stageLabel(job.stage)}` : ""}
          </p>
          <p className="font-mono text-fg-muted">{job.id}</p>
          <JobStages jobId={job.id} active />
          <Link href={`/sessions/${session.id}`} className="text-info underline">Open session</Link>
        </section>
      ))}

      {/* Primary Navigation Tabs */}
      <div className="mt-6 flex border-b border-line-subtle">
        <button
          onClick={() => setActiveTab("requests")}
          className={`flex items-center gap-2 border-b-2 px-4 py-2.5 text-xs font-semibold transition-colors ${
            activeTab === "requests"
              ? "border-info text-info"
              : "border-transparent text-fg-muted hover:text-fg"
          }`}
        >
          <Sparkles className="h-4 w-4" />
          <span>What to capture next{requestsRead.error ? "" : ` (${requests.filter((r) => r.status === "open").length})`}</span>
        </button>

        <button
          onClick={() => setActiveTab("upload")}
          className={`flex items-center gap-2 border-b-2 px-4 py-2.5 text-xs font-semibold transition-colors ${
            activeTab === "upload"
              ? "border-info text-info"
              : "border-transparent text-fg-muted hover:text-fg"
          }`}
        >
          <Camera className="h-4 w-4" />
          <span>Add Photographs</span>
        </button>

        <button
          onClick={() => setActiveTab("sessions")}
          className={`flex items-center gap-2 border-b-2 px-4 py-2.5 text-xs font-semibold transition-colors ${
            activeTab === "sessions"
              ? "border-info text-info"
              : "border-transparent text-fg-muted hover:text-fg"
          }`}
        >
          <History className="h-4 w-4" />
          <span>Recent Sessions{sessionsRead.error ? "" : ` (${sessions.length})`}</span>
        </button>
      </div>

      {/* Tab 1: Capture Requests */}
      {activeTab === "requests" && (
        <div className="mt-6">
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
                onClick={requestsRead.refetch}
                className="flex items-center gap-1.5 text-xs text-fg-muted hover:text-fg"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loadingRequests ? "animate-spin" : ""}`} />
                <span>Refresh</span>
              </button>
            )}
          </div>

          {actionError && <StateBlock className="mb-4" kind="error" title="Request not updated" reason={actionError} />}

          {!worldId ? (
            <div className="rounded-xl border border-dashed border-line-subtle p-8 text-center">
              <Sparkles className="mx-auto h-8 w-8 text-fg-subtle" />
              <h3 className="mt-2 text-sm font-semibold text-fg">No world selected</h3>
              <p className="mt-1 text-xs text-fg-muted">
                Select a reconstructed world to inspect its unobserved areas and guidance requests.
              </p>
              <Link
                href="/worlds"
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary hover:bg-primary-hover"
              >
                Browse Worlds
              </Link>
            </div>
          ) : requestsRead.error ? (
            <StateBlock kind="error" title="Could not load capture requests" reason={say(requestsRead.error)} action={{ label: "Retry", onClick: requestsRead.refetch }} />
          ) : loadingRequests ? (
            <StateBlock kind="loading" title="Loading capture requests…" />
          ) : filteredRequests.length === 0 ? (
            <div className="rounded-xl border border-dashed border-line-subtle p-8 text-center">
              <CheckCircle2 className="mx-auto h-8 w-8 text-success" />
              <h3 className="mt-2 text-sm font-semibold text-fg">No {statusFilter} capture requests</h3>
              <p className="mt-1 text-xs text-fg-muted">
                {statusFilter === "open"
                  ? "All structural surfaces currently have sufficient coverage, or new requests have not yet been generated."
                  : `No requests with status ${statusFilter}.`}
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
              {filteredRequests.map((req) => (
                <CaptureRequestCard
                  key={req.id}
                  request={req}
                  onAddPhoto={() => setActiveTab("upload")}
                  onDismiss={handleDismiss}
                  onSatisfy={handleSatisfy}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* Tab 2: Upload Photographs */}
      {activeTab === "upload" && (
        <div className="mt-6 flex flex-col items-center">
          <div className="w-full max-w-3xl">
            <div className="mb-4 text-center">
              <h3 className="text-base font-semibold text-fg">
                {worldId ? `Upload capture session for ${worldId}` : "Upload large photo set to a capture session"}
              </h3>
              <p className="mt-1 text-xs text-fg-muted">
                Files upload in bounded concurrent batches and are preserved per-file. Start reconstruction
                explicitly once your capture set is complete.
              </p>
            </div>

            <SessionUploadQueue
              worldId={worldId || undefined}
              onSessionCreated={sessionsRead.refetch}
              onReconstructionStarted={() => {
                jobsRead.refetch();
                if (worldId) router.push(`/worlds/${worldId}`);
              }}
            />

            <PhotoDropZone pathOnly className="mt-3" worldId={worldId || null} onCreated={(res) => router.push(`/worlds/${res.world_id}`)} />

            <button
              type="button"
              onClick={() => setShowReadiness((v) => !v)}
              aria-expanded={showReadiness}
              data-testid="reconstruct-readiness-toggle"
              className="mt-3 text-xs underline text-fg-muted hover:text-[var(--accent)]"
            >
              {showReadiness ? "Hide machine readiness" : "Check machine readiness"}
            </button>
            {showReadiness && (
              <div className="mt-2">
                <ReadinessPanel onClose={() => setShowReadiness(false)} />
              </div>
            )}

            {qualityRead.error && <StateBlock className="mt-4" kind="error" title="Could not load photo checks" reason={say(qualityRead.error)} action={{ label: "Retry", onClick: qualityRead.refetch }} />}
            {problems.length > 0 && (
              <ul aria-label="Photos with a problem" className="mt-4 grid grid-cols-1 gap-2 md:grid-cols-2">
                {problems.slice(0, 50).map(({ photo, worst }) => (
                  <li key={photo.id} className="rounded-lg border border-line-subtle p-3 text-xs">
                    <p className="truncate font-medium text-fg">{photo.name}</p>
                    <p className={worst.status === "fail" ? "text-error" : "text-warning"}>{worst.message}</p>
                  </li>
                ))}
              </ul>
            )}
            {problems.length > 50 && <p className="mt-1 text-xs text-fg-muted">{problems.length - 50} more photos have a problem.</p>}
          </div>
        </div>
      )}

      {/* Tab 3: Recent Sessions */}
      {activeTab === "sessions" && (
        <div className="mt-6">
          {sessionsRead.error ? (
            <StateBlock kind="error" title="Could not load capture sessions" reason={say(sessionsRead.error)} action={{ label: "Retry", onClick: sessionsRead.refetch }} />
          ) : sessionsRead.isLoading ? (
            <StateBlock kind="loading" title="Loading sessions…" />
          ) : sessions.length === 0 ? (
            <div className="rounded-xl border border-dashed border-line-subtle p-8 text-center">
              <Clock className="mx-auto h-8 w-8 text-fg-subtle" />
              <h3 className="mt-2 text-sm font-semibold text-fg">No capture sessions yet</h3>
              <p className="mt-1 text-xs text-fg-muted">
                Upload photos to launch an ingestion session.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-line-subtle rounded-xl border border-line-subtle bg-surface/60 overflow-hidden">
              {sessions.map((sess) => (
                <div
                  key={sess.id}
                  className="flex items-center justify-between p-4 hover:bg-elevated/40 transition-colors"
                >
                  <div className="flex items-center gap-3">
                    <Camera className="h-5 w-5 text-fg-muted" />
                    <div>
                      <div className="text-sm font-medium text-fg">{sess.name || sess.id}</div>
                      <div className="text-xs text-fg-muted">
                        {sess.location ? `${sess.location} · ` : ""}{sess.state}
                      </div>
                    </div>
                  </div>

                  <Link
                    href={`/sessions/${sess.id}`}
                    className="flex items-center gap-1 text-xs font-semibold text-info hover:text-info"
                  >
                    <span>View Session</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
