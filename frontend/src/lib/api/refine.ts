import { ApiError, apiPost } from "./client";

export const REFINE_MAX_ITERATIONS_MIN = 1;
export const REFINE_MAX_ITERATIONS_MAX = 10;
export const REFINE_TIME_BUDGET_MAX_S = 120;

export interface RefineWorldRequest {
  max_iterations?: number;
  time_budget_s?: number;
}

export interface RefinementReport {
  tasks_evaluated: number;
  tasks_succeeded: number;
  tasks_unavailable: number;
  stop_reason: string;
  iterations: number;
  history: Record<string, unknown>[];
  engines_registered: string[];
}

export interface RefineWorldResponse {
  committed: boolean;
  version_id: string | null;
  parent_version_id?: string | null;
  report: RefinementReport;
  reason?: string;
}

export async function refineWorld(
  worldId: string,
  options: RefineWorldRequest = {},
): Promise<RefineWorldResponse> {
  const id = worldId.trim();
  if (!id) {
    throw new ApiError({
      message: "World ID is required to run refinement.",
      status: 400,
      code: "invalid_request",
      retryable: false,
    });
  }

  const maxIterations = options.max_iterations ?? 5;
  if (
    !Number.isInteger(maxIterations) ||
    maxIterations < REFINE_MAX_ITERATIONS_MIN ||
    maxIterations > REFINE_MAX_ITERATIONS_MAX
  ) {
    throw new ApiError({
      message: `max_iterations must be an integer between ${REFINE_MAX_ITERATIONS_MIN} and ${REFINE_MAX_ITERATIONS_MAX}.`,
      status: 422,
      code: "validation_failed",
      retryable: false,
    });
  }

  const timeBudgetS = options.time_budget_s ?? 30.0;
  if (
    typeof timeBudgetS !== "number" ||
    !Number.isFinite(timeBudgetS) ||
    timeBudgetS <= 0 ||
    timeBudgetS > REFINE_TIME_BUDGET_MAX_S
  ) {
    throw new ApiError({
      message: `time_budget_s must be greater than 0 and at most ${REFINE_TIME_BUDGET_MAX_S}s.`,
      status: 422,
      code: "validation_failed",
      retryable: false,
    });
  }

  const data = await apiPost<RefineWorldResponse>(
    `/api/worlds/${encodeURIComponent(id)}/refine`,
    { max_iterations: maxIterations, time_budget_s: timeBudgetS },
    { timeoutMs: Math.max(45_000, Math.ceil(timeBudgetS * 1000) + 10_000) },
  );

  if (!data || typeof data.committed !== "boolean" || !data.report || typeof data.report !== "object") {
    throw new ApiError({
      message: "The Reality Engine API returned an unexpected refinement response.",
      status: 502,
      code: "server_error",
      retryable: true,
    });
  }

  return data;
}
