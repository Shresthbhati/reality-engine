/**
 * View-model for live machine RAM and VRAM pressure (from GET /api/status -> resources).
 *
 * Rules:
 * - Never invent or zero-fill missing readings: null/missing stays "Not measured" / "Unavailable".
 * - Whole-device VRAM readings (torch.cuda.mem_get_info / nvidia-smi) are explicitly labelled
 *   as whole-device estimates / upper bounds when per-process VRAM usage is unavailable.
 * - Stale readings (missing timestamp or older than RESOURCE_STALE_AFTER_MS) are flagged explicitly.
 */
import type { ResourceSnapshotDto } from "./types.ts";

export const RESOURCE_STALE_AFTER_MS = 30_000;

export type PressureLevel = "normal" | "elevated" | "high" | "unavailable";

export interface ResourceMetricView {
  level: PressureLevel;
  summary: string;
  detail: string | null;
  isEstimate: boolean;
}

export interface ResourcePressureView {
  ram: ResourceMetricView;
  vram: ResourceMetricView;
  overall: PressureLevel;
  stale: boolean;
  staleReason: string | null;
  measuredAt: string | null;
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v >= 0;
}

export function formatMemoryMb(mb: number | null | undefined): string | null {
  if (!isFiniteNumber(mb)) return null;
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
  return `${Math.round(mb)} MB`;
}

export function classifyMemoryPressure(
  freeMb: number | null | undefined,
  totalMb: number | null | undefined,
  kind: "ram" | "vram",
): PressureLevel {
  if (!isFiniteNumber(freeMb)) return "unavailable";
  const highFloor = kind === "ram" ? 1536 : 1024;
  const elevatedFloor = kind === "ram" ? 3072 : 2048;
  const ratio = isFiniteNumber(totalMb) && totalMb > 0 ? freeMb / totalMb : null;

  if (freeMb < highFloor || (ratio !== null && ratio < 0.12)) return "high";
  if (freeMb < elevatedFloor || (ratio !== null && ratio < 0.22)) return "elevated";
  return "normal";
}

function worstLevel(a: PressureLevel, b: PressureLevel): PressureLevel {
  const rank: Record<PressureLevel, number> = {
    high: 3,
    elevated: 2,
    normal: 1,
    unavailable: 0,
  };
  return rank[a] >= rank[b] ? a : b;
}

export function checkResourceStaleness(
  measuredAt: string | null | undefined,
  nowMs: number = Date.now(),
  staleAfterMs: number = RESOURCE_STALE_AFTER_MS,
): { stale: boolean; reason: string | null } {
  if (!measuredAt) {
    return { stale: true, reason: "Measurement timestamp missing" };
  }
  const parsed = Date.parse(measuredAt);
  if (Number.isNaN(parsed)) {
    return { stale: true, reason: "Measurement timestamp invalid" };
  }
  const ageMs = Math.max(0, nowMs - parsed);
  if (ageMs > staleAfterMs) {
    const secs = Math.round(ageMs / 1000);
    const ageText = secs >= 60 ? `${Math.round(secs / 60)}m ago` : `${secs}s ago`;
    return { stale: true, reason: `Reading from ${ageText} (may be stale)` };
  }
  return { stale: false, reason: null };
}

export function buildResourcePressureView(
  resources: ResourceSnapshotDto | null | undefined,
  nowMs: number = Date.now(),
  staleAfterMs: number = RESOURCE_STALE_AFTER_MS,
): ResourcePressureView {
  if (!resources) {
    return {
      ram: { level: "unavailable", summary: "RAM: Not measured", detail: null, isEstimate: false },
      vram: { level: "unavailable", summary: "VRAM: Unavailable", detail: null, isEstimate: false },
      overall: "unavailable",
      stale: true,
      staleReason: "No resource snapshot returned",
      measuredAt: null,
    };
  }

  const ramDto = resources.ram ?? null;
  const availRam = formatMemoryMb(ramDto?.available_mb);
  const totalRam = formatMemoryMb(ramDto?.total_mb);
  const rssRam = formatMemoryMb(ramDto?.process_rss_mb);
  const ramLevel = classifyMemoryPressure(ramDto?.available_mb, ramDto?.total_mb, "ram");
  const ramSummary = availRam
    ? totalRam
      ? `RAM: ${availRam} / ${totalRam} free`
      : `RAM: ${availRam} free`
    : "RAM: Not measured";
  const ramDetail = rssRam ? `Worker RSS ${rssRam}` : null;

  const vramDto = resources.vram ?? null;
  const freeVram = formatMemoryMb(vramDto?.free_mb);
  const totalVram = formatMemoryMb(vramDto?.total_mb);
  const vramLevel = classifyMemoryPressure(vramDto?.free_mb, vramDto?.total_mb, "vram");
  const isWholeDevice = vramDto?.scope === "whole_device";
  const vramSummary = freeVram
    ? totalVram
      ? `VRAM: ${freeVram} / ${totalVram} free`
      : `VRAM: ${freeVram} free`
    : "VRAM: Unavailable";

  let vramDetail: string | null = null;
  if (freeVram && isWholeDevice) {
    const src = vramDto?.source && vramDto.source !== "unknown" ? ` via ${vramDto.source}` : "";
    vramDetail = `Whole-device estimate / upper bound${src} (per-process usage unavailable)`;
  } else if (!freeVram && vramDto?.source && vramDto.source !== "unknown") {
    vramDetail = `Source: ${vramDto.source}`;
  }

  const staleness = checkResourceStaleness(resources.measured_at, nowMs, staleAfterMs);

  return {
    ram: {
      level: ramLevel,
      summary: ramSummary,
      detail: ramDetail,
      isEstimate: false,
    },
    vram: {
      level: vramLevel,
      summary: vramSummary,
      detail: vramDetail,
      isEstimate: Boolean(freeVram && isWholeDevice),
    },
    overall: worstLevel(ramLevel, vramLevel),
    stale: staleness.stale,
    staleReason: staleness.reason,
    measuredAt: resources.measured_at ?? null,
  };
}
