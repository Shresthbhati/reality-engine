"use client";

import { useState, useEffect, useCallback, useMemo } from "react";
import type { WorldRow, SessionRow, EvidenceRow, WorldVersionRow } from "@/lib/types";
import type { WorldIR, CamerasPayload } from "@/types/worldir";
import { listWorlds, listWorldVersions } from "./worlds";
import { listSessions } from "./sessions";
import { listEvidence } from "./evidence";
import { fetchWorldIR, fetchWorldPoints, fetchWorldCameras, fetchWorldReport, fetchCompiledPackage } from "./worldir";
import { useWorldStatus } from "./reconstructions";
import { buildInteriorModel } from "@/lib/interior/model";
import { classifyReconstruction } from "@/lib/interior/status";

export interface UseApiResult<T> {
  data: T | null;
  isLoading: boolean;
  error: Error | null;
  refetch: () => void;
}

export function useApi<T>(
  fetcher: () => Promise<T>,
  deps: unknown[] = [],
): UseApiResult<T> {
  const [data, setData] = useState<T | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [trigger, setTrigger] = useState(0);

  const refetch = useCallback(() => {
    setIsLoading(true);
    setError(null);
    setTrigger((t) => t + 1);
  }, []);

  // A change in deps/trigger restarts the read: reset status during render, not in the effect.
  const key = [...deps, trigger];
  const [loadedKey, setLoadedKey] = useState(key);
  if (key.length !== loadedKey.length || key.some((k, i) => !Object.is(k, loadedKey[i]))) {
    setLoadedKey(key);
    setIsLoading(true);
    setError(null);
  }

  useEffect(() => {
    let cancelled = false;
    fetcher()
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setIsLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err : new Error(String(err)));
          setIsLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, trigger]);

  return { data, isLoading, error, refetch };
}

export function useWorlds() {
  return useApi(async () => {
    const res = await listWorlds();
    return res.rows;
  });
}

export function useSessions(worldId?: string | null) {
  return useApi(async () => {
    const res = await listSessions({ worldId });
    return res.rows;
  }, [worldId]);
}

export function useEvidence(sessionId?: string | null) {
  return useApi(async () => {
    const res = await listEvidence({ sessionId: sessionId || undefined });
    return res.rows;
  }, [sessionId]);
}

/** `version` selects an earlier immutable version; omitted/null = the world's current one. */
export function useWorldIR(worldId: string | null, version?: string | null, refreshKey?: string | null) {
  return useApi(
    () => (worldId ? fetchWorldIR(worldId, version) : Promise.resolve(null)),
    [worldId, version, refreshKey],
  );
}

export function useWorldPoints(worldId: string | null, version?: string | null, refreshKey?: string | null) {
  return useApi(
    () => (worldId ? fetchWorldPoints(worldId, version) : Promise.resolve(null)),
    [worldId, version, refreshKey],
  );
}

export function useWorldCameras(worldId: string | null, version?: string | null, refreshKey?: string | null) {
  return useApi(
    () => (worldId ? fetchWorldCameras(worldId, version) : Promise.resolve(null)),
    [worldId, version, refreshKey],
  );
}

export function useWorldReport(worldId: string | null) {
  return useApi(
    () => (worldId ? fetchWorldReport(worldId) : Promise.resolve(null)),
    [worldId],
  );
}

/** Compiled world package (WorldIR -> compiled runtime package) for the latest
 * completed reconstruction job. Null when no compiled package exists yet. */
export function useCompiledPackage(worldId: string | null) {
  return useApi(
    () => (worldId ? fetchCompiledPackage(worldId) : Promise.resolve(null)),
    [worldId],
  );
}

/** `refreshKey` (the current model version id) refetches the lineage when a new version lands while the page is open. */
export function useWorldVersions(worldId: string | null, refreshKey?: string | null) {
  return useApi(async () => {
    if (!worldId) return [] as WorldVersionRow[];
    const dtos = await listWorldVersions(worldId);
    return dtos.map((v) => ({
      id: v.id,
      worldId: v.world_id,
      parentVersionId: v.parent_version_id ?? null,
      label: v.created_at ?? v.id,
      createdAt: v.created_at ?? v.id,
      changeSummary: `${v.changed_entity_ids?.length ?? 0} entities changed`,
      isCurrent: v.is_current ?? false,
    })) satisfies WorldVersionRow[];
  }, [worldId, refreshKey]);
}

/** Interior workspace data projected from the world's current persisted version. */
export function useInterior(worldId: string | null) {
  const [settledRefresh, setSettledRefresh] = useState(0);
  const onSettled = useCallback(() => setSettledRefresh((n) => n + 1), []);
  const { status: worldStatus, error: statusError, loading: statusLoading } = useWorldStatus(worldId, onSettled);
  const versionId = worldStatus?.model?.version_id ?? null;
  const resource = useApi(async () => {
    if (!worldId) return { worldIR: null, report: null, versions: [] as WorldVersionRow[] };
    const [worldIR, report, dtos] = await Promise.all([
      fetchWorldIR(worldId, versionId),
      fetchWorldReport(worldId),
      listWorldVersions(worldId),
    ]);
    const versions = dtos.map((v) => ({
      id: v.id,
      worldId: v.world_id,
      parentVersionId: v.parent_version_id ?? null,
      label: v.created_at ?? v.id,
      createdAt: v.created_at ?? v.id,
      changeSummary: `${v.changed_entity_ids?.length ?? 0} entities changed`,
      isCurrent: v.is_current ?? false,
    })) satisfies WorldVersionRow[];
    return { worldIR, report, versions };
  }, [worldId, versionId, settledRefresh]);

  const model = useMemo(
    () => buildInteriorModel(resource.data?.worldIR ?? null, versionId),
    [resource.data?.worldIR, versionId],
  );
  const status = useMemo(
    () => classifyReconstruction(model, resource.data?.report ?? null, worldStatus?.job ?? null),
    [model, resource.data?.report, worldStatus?.job],
  );

  return {
    model,
    status,
    versions: resource.data?.versions ?? [],
    isLoading: resource.isLoading || statusLoading,
    error: resource.error ?? statusError,
    refetch: resource.refetch,
  };
}
