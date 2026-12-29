import type { CamerasPayload, PipelineReport, WorldIR } from "@/types/worldir";
import type { CompiledWorldPackageDto } from "./types";
import { apiGet, isApiError, withQuery } from "./client";

/** Null means "no version compiled yet" (the backend's own 404 for that
 * case) -- a real, honest, non-error state. Any OTHER failure (network
 * unreachable, 5xx, a 404 racing a just-succeeded reconstruction before the
 * world's current_version_id lands) must NOT be swallowed into the same
 * null, or the UI can't tell "never reconstructed" from "failed to load" --
 * which is how a reconstruction that just succeeded could look, to the
 * user, like it never happened. */
export async function fetchWorldIR(worldId: string, version?: string | null): Promise<WorldIR | null> {
  try {
    return await apiGet<WorldIR>(
      withQuery(`/api/worlds/${encodeURIComponent(worldId)}/worldir`, { version }),
    );
  } catch (err) {
    if (isApiError(err) && err.status === 404) return null;
    throw err;
  }
}

/** Same "404 is the only real null" rule as fetchWorldIR above -- see its
 * comment. A raw fetch(), not apiGet(), so the 404 check is a status code
 * rather than an ApiError. */
export async function fetchWorldPoints(
  worldId: string,
  version?: string | null,
): Promise<ArrayBuffer | null> {
  const res = await fetch(withQuery(`/api/worlds/${encodeURIComponent(worldId)}/points`, { version }));
  if (res.status === 404) return null;
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? body?.error ?? `Failed to load points (HTTP ${res.status}).`);
  }
  return await res.arrayBuffer();
}

export async function fetchWorldCameras(
  worldId: string,
  version?: string | null,
): Promise<CamerasPayload | null> {
  try {
    return await apiGet<CamerasPayload>(
      withQuery(`/api/worlds/${encodeURIComponent(worldId)}/cameras`, { version }),
    );
  } catch (err) {
    if (isApiError(err) && err.status === 404) return null;
    throw err;
  }
}

/** Real compile-pipeline stage facts for the world's current version
 * (cameras registered, scale state, entity counts, …) -- the CLI's
 * report.json, bridged through WorldStore. Null (not fabricated data)
 * when no version has been compiled yet. */
export async function fetchWorldReport(worldId: string): Promise<PipelineReport | null> {
  try {
    return await apiGet<PipelineReport>(`/api/worlds/${encodeURIComponent(worldId)}/report`);
  } catch (err) {
    if (isApiError(err) && err.status === 404) return null;
    throw err;
  }
}

/** Compiled world package (WorldIR -> compiled runtime package) for the latest
 * completed reconstruction job. Null when no compiled package exists yet.
 * Returns null (not an error) on 404 so the UI can show "no compiled package"
 * honestly instead of fabricating one. */
export async function fetchCompiledPackage(worldId: string): Promise<CompiledWorldPackageDto | null> {
  try {
    return await apiGet<CompiledWorldPackageDto>(
      `/api/worlds/${encodeURIComponent(worldId)}/compiled-package`,
    );
  } catch (err) {
    if (isApiError(err) && err.status === 404) return null;
    throw err;
  }
}