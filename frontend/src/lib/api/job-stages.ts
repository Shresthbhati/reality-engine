/** Pipeline stage attempts for a job (mirrors apps/api/routes_jobs.py GET /{job_id}/stages). */
import { apiGet } from "./client.ts";

export type StageStatus = "succeeded" | "degraded" | "skipped" | "failed" | "unknown";

export interface JobStageResources {
  needRamMb: number | null;
  needVramMb: number | null;
  waitedS: number | null;
  refused: boolean;
  peakRssMb: number | null;
}

export interface JobStage {
  name: string;
  status: StageStatus;
  attempt: number;
  durationS: number | null;
  warnings: string[];
  error: string | null;
  resources?: JobStageResources;
}

const KNOWN: ReadonlySet<string> = new Set(["succeeded", "degraded", "skipped", "failed"]);

function finiteOrNull(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function parseStageResources(raw: unknown): JobStageResources | null {
  if (!raw || typeof raw !== "object") return null;
  const m = raw as Record<string, unknown>;
  const needRamMb = finiteOrNull(m.admission_need_ram_mb);
  const needVramMb = finiteOrNull(m.admission_need_vram_mb);
  const waitedS = finiteOrNull(m.admission_waited_s);
  const refused = Boolean(m.admission_refused);
  const peakRssMb = finiteOrNull(m.peak_rss_mb);
  if (
    needRamMb === null &&
    needVramMb === null &&
    waitedS === null &&
    !refused &&
    peakRssMb === null
  ) {
    return null;
  }
  return { needRamMb, needVramMb, waitedS, refused, peakRssMb };
}

export function parseJobStages(body: unknown): JobStage[] {
  const items = (body as { items?: unknown } | null)?.items;
  if (!Array.isArray(items)) throw new Error("job stages: unexpected response shape");
  return items.map((r: Record<string, unknown>) => {
    const resources = parseStageResources(r.metrics);
    return {
      name: String(r.name),
      status: typeof r.status === "string" && KNOWN.has(r.status) ? (r.status as StageStatus) : "unknown",
      attempt: Number(r.attempt),
      durationS: typeof r.duration_s === "number" ? r.duration_s : null,
      warnings: Array.isArray(r.warnings) ? r.warnings.map(String) : [],
      error: typeof r.error === "string" ? r.error : null,
      ...(resources ? { resources } : {}),
    };
  });
}

export async function fetchJobStages(jobId: string): Promise<JobStage[]> {
  return parseJobStages(await apiGet<unknown>(`/api/jobs/${encodeURIComponent(jobId)}/stages`));
}

export interface StageOutcomeSummary {
  earliestFailed: JobStage | null;
  counts: Record<StageStatus, number>;
}

/** Summarise recorded stage outcomes and identify the earliest failed stage. */
export function summarizeStageOutcomes(stages: JobStage[]): StageOutcomeSummary {
  const counts: Record<StageStatus, number> = {
    succeeded: 0,
    degraded: 0,
    skipped: 0,
    failed: 0,
    unknown: 0,
  };
  let earliestFailed: JobStage | null = null;
  for (const s of stages) {
    counts[s.status] += 1;
    if (s.status === "failed" && earliestFailed === null) {
      earliestFailed = s;
    }
  }
  return { earliestFailed, counts };
}
