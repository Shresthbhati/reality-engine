/**
 * Machine readiness & admission-refusal helpers.
 *
 * Strictly truthful: every tool, runtime, queue, and resource figure comes from
 * real backend responses (`/api/system/tools`, `/api/system/verification`,
 * `/api/system/workers`, or `/api/worlds/{id}/status` failure diagnostics).
 * Missing hardware metrics are reported as unavailable/not reported — never
 * estimated or fabricated.
 */

import type { SystemTools } from "./system-tools";
import type { WorldStatus } from "./reconstructions";

export interface RuntimeAvailabilityItem {
  name: string;
  status: "AVAILABLE" | "UNAVAILABLE" | "FAILED" | string;
  detail: string;
}

export interface SystemVerificationResponse {
  levels: string[];
  external_pending_label: string;
  tally: Record<string, number>;
  runtime?: RuntimeAvailabilityItem[];
}

export interface WorkersDiagnostics {
  queue_depth: number;
  running: number;
  terminal: {
    succeeded: number;
    partial: number;
    failed: number;
    cancelled: number;
  };
  stale_running: number;
  live_workers: number;
  oldest_queued_age_s: number | null;
  stale_after_s: number;
}

export interface EndpointState<T> {
  status: "ok" | "unavailable" | "permission_denied" | "error";
  data: T | null;
  error: string | null;
  httpStatus: number | null;
}

export interface ReadinessSnapshot {
  fetchedAt: string;
  tools: EndpointState<SystemTools>;
  verification: EndpointState<SystemVerificationResponse>;
  workers: EndpointState<WorkersDiagnostics>;
}

export interface ParsedAdmission {
  isAdmissionRefusal: boolean;
  waitedSeconds: number | null;
  ram: {
    requiredMb: number;
    reserveMb: number | null;
    availableMb: number;
  } | null;
  vram: {
    requiredMb: number;
    freeMb: number | null;
    detail: string | null;
  } | null;
  rawMessage: string;
}

export type EffectiveRuntimeCategory =
  | "resource_refused"
  | "queued"
  | "running"
  | "degraded"
  | "failed"
  | "cancelled"
  | "succeeded"
  | "capturing";

export interface RuntimeClassification {
  category: EffectiveRuntimeCategory;
  label: string;
  admission: ParsedAdmission | null;
}

export const READINESS_STALE_MS = 30_000;

export function isReadinessStale(fetchedAt: string | null | undefined, nowMs: number = Date.now()): boolean {
  if (!fetchedAt) return false;
  const parsed = Date.parse(fetchedAt);
  if (Number.isNaN(parsed)) return false;
  return nowMs - parsed > READINESS_STALE_MS;
}

async function fetchEndpoint<T>(path: string): Promise<EndpointState<T>> {
  try {
    const res = await fetch(path, { cache: "no-store" });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`.trim();
      try {
        const body = (await res.json()) as { detail?: string; message?: string };
        if (typeof body?.detail === "string" && body.detail.trim()) detail = body.detail;
        else if (typeof body?.message === "string" && body.message.trim()) detail = body.message;
      } catch {
        // Non-JSON error body; keep status text.
      }
      if (res.status === 403 || res.status === 401) {
        return { status: "permission_denied", data: null, error: detail, httpStatus: res.status };
      }
      if (res.status === 502 || res.status === 503 || res.status === 504 || res.status === 404) {
        return { status: "unavailable", data: null, error: detail, httpStatus: res.status };
      }
      return { status: "error", data: null, error: detail, httpStatus: res.status };
    }
    const data = (await res.json()) as T;
    return { status: "ok", data, error: null, httpStatus: res.status };
  } catch (err) {
    const message = err instanceof Error ? err.message : "Network error";
    return { status: "unavailable", data: null, error: message, httpStatus: null };
  }
}

export async function fetchReadinessSnapshot(): Promise<ReadinessSnapshot> {
  const [tools, verification, workers] = await Promise.all([
    fetchEndpoint<SystemTools>("/api/system/tools"),
    fetchEndpoint<SystemVerificationResponse>("/api/system/verification"),
    fetchEndpoint<WorkersDiagnostics>("/api/system/workers"),
  ]);
  return {
    fetchedAt: new Date().toISOString(),
    tools,
    verification,
    workers,
  };
}

/**
 * Parse backend `admission refused` error messages (from `engine/hardware/admission.py`)
 * without inventing any numbers that were not reported.
 */
export function parseAdmissionFailure(
  message: string | null | undefined,
  failureKind?: string | null,
): ParsedAdmission | null {
  const raw = (message ?? "").trim();
  const kindIsRefusal = failureKind === "resource_refused" || failureKind === "admission_refused";
  const textIsRefusal =
    /admission\s+refused/i.test(raw) ||
    /insufficient\s+(?:memory|ram|vram|disk)/i.test(raw);
  if (!kindIsRefusal && !textIsRefusal) return null;

  const waitMatch = raw.match(/after\s+waiting\s+(\d+(?:\.\d+)?)s/i);
  const waitedSeconds = waitMatch ? Number(waitMatch[1]) : null;

  const ramMatch = raw.match(
    /RAM:\s*need\s+(\d+(?:\.\d+)?)\s*MB(?:\s*\+\s*(\d+(?:\.\d+)?)\s*MB\s*reserve)?,\s*(\d+(?:\.\d+)?)\s*MB\s*available/i,
  );
  const ram = ramMatch
    ? {
        requiredMb: Number(ramMatch[1]),
        reserveMb: ramMatch[2] !== undefined ? Number(ramMatch[2]) : null,
        availableMb: Number(ramMatch[3]),
      }
    : null;

  let vram: ParsedAdmission["vram"] = null;
  const vramFreeMatch = raw.match(/VRAM:\s*need\s+(\d+(?:\.\d+)?)\s*MB,\s*(\d+(?:\.\d+)?)\s*MB\s*free/i);
  if (vramFreeMatch) {
    vram = {
      requiredMb: Number(vramFreeMatch[1]),
      freeMb: Number(vramFreeMatch[2]),
      detail: null,
    };
  } else {
    const vramDetailMatch = raw.match(/VRAM:\s*need\s+(\d+(?:\.\d+)?)\s*MB\s+but\s+([^;]+)/i);
    if (vramDetailMatch) {
      vram = {
        requiredMb: Number(vramDetailMatch[1]),
        freeMb: null,
        detail: vramDetailMatch[2].trim(),
      };
    }
  }

  return {
    isAdmissionRefusal: true,
    waitedSeconds,
    ram,
    vram,
    rawMessage: raw,
  };
}

export function classifyReconstructionState(status: WorldStatus): RuntimeClassification {
  const admission = status.failure
    ? parseAdmissionFailure(status.failure.message, status.failure.kind)
    : null;

  if (status.state === "FAILED" && admission) {
    return {
      category: "resource_refused",
      label: "Resource refused",
      admission,
    };
  }
  if (status.job?.status === "queued" && status.in_progress) {
    return {
      category: "queued",
      label: "Queued",
      admission: null,
    };
  }
  if (status.in_progress && status.state !== "CAPTURING") {
    return {
      category: "running",
      label: status.state_label,
      admission: null,
    };
  }
  if (status.state === "PARTIALLY_COMPLETE" || status.state === "NEEDS_MORE_EVIDENCE") {
    return {
      category: "degraded",
      label: status.state_label,
      admission: null,
    };
  }
  if (status.state === "FAILED") {
    return {
      category: "failed",
      label: status.state_label,
      admission: null,
    };
  }
  if (status.state === "CANCELLED") {
    return {
      category: "cancelled",
      label: status.state_label,
      admission: null,
    };
  }
  if (status.state === "READY_TO_INSPECT") {
    return {
      category: "succeeded",
      label: status.state_label,
      admission: null,
    };
  }
  return {
    category: "capturing",
    label: status.state_label,
    admission: null,
  };
}
