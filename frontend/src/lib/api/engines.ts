/**
 * Engine (technology) API client.
 *
 * Mirrors `apps/api/routes_technologies.py` (`GET /api/technologies`) and maps
 * the backend DTOs onto `Engine` view models via `lib/studio/engine-model.ts`.
 * Never returns fabricated data - a failed request throws an `ApiError` so the
 * UI can show an honest error state.
 */

import { apiGet } from "./client";
import { engineFromDescriptor, type Engine, type EngineProfileState, loadEngineState, saveEngineState, subscribeEngineState } from "../studio/engine-model";

export interface EnginesResponse {
  items: Engine[];
  summary: Record<string, unknown>;
}

/** Fetch and map the live technology catalogue from the backend API. */
export async function getEngines(): Promise<EnginesResponse> {
  const data = await apiGet<{
    items: Array<{
      id: string;
      name: string;
      subsystem: string;
      license: string;
      repo_url: string;
      description: string;
      reality_engine_role: string;
      hardware_tier: string;
      evaluation_priority: number;
      available: boolean;
      classification: string;
      verification_status: string;
      notes: string;
      target_metrics: string[];
    }>;
    summary: Record<string, unknown>;
  }>("/api/technologies");

  const state = loadEngineState();
  const items = data.items.map((d) => engineFromDescriptor(d, state.profile, state.selectedById));

  return { items, summary: data.summary ?? {} };
}

/** Load persisted engine preferences (profile + per-engine overrides). */
export async function loadEnginePreferences(): Promise<EngineProfileState> {
  return loadEngineState();
}

/** Persist engine preferences (profile + per-engine overrides). */
export async function saveEnginePreferences(state: EngineProfileState): Promise<void> {
  saveEngineState(state);
}

/** Subscribe to engine-preference changes across tabs/windows. */
export function subscribeEnginePreferences(cb: () => void): () => void {
  return subscribeEngineState(cb);
}
