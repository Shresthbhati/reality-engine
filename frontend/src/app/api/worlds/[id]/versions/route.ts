import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendFetch } from "@/lib/api/backend";

/**
 * Thin proxy to the FastAPI contract
 * `GET /api/worlds/{world_id}/versions` (apps/api/routes_worlds.py), which
 * mirrors real WorldStore lineage.
 *
 * The previous process-local `VERSION_STORE` — seeded with a fabricated
 * "v1-canonical-baseline" version, and appended to by the commit route — is
 * gone. Lineage that lives only in a Node array is not a version, and serving
 * it with `is_current: true` is a fabricated result. Empty lineage is reported
 * honestly; an unreachable API is a 503 rather than a silently empty list.
 */
export async function GET(
  request: NextRequest,
  context: { params: Promise<{ id: string }> }
) {
  const { id } = await context.params;
  void request;

  try {
    const response = await backendFetch(
      `${BACKEND_URL}/api/worlds/${encodeURIComponent(id)}/versions`,
      {
        headers: { Accept: "application/json" },
        signal: AbortSignal.timeout(10000),
      }
    );

    const text = await response.text();
    let data: { items?: unknown; detail?: string } | null = null;
    if (text) {
      try {
        data = JSON.parse(text) as { items?: unknown; detail?: string };
      } catch {
        data = null;
      }
    }

    if (!response.ok) {
      return NextResponse.json(
        {
          detail: data?.detail ?? `Version lineage request failed with HTTP ${response.status}`,
          world_id: id,
          available: false,
        },
        { status: response.status }
      );
    }

    if (data === null) {
      return NextResponse.json(
        {
          detail: "API returned a non-JSON version lineage response",
          world_id: id,
          available: false,
        },
        { status: 502 }
      );
    }

    // A world with no computed versions is an honest empty lineage, not an error.
    return NextResponse.json({ items: data?.items ?? [] });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      {
        detail: `Failed to reach the Reality Engine API for version lineage: ${message}`,
        world_id: id,
        available: false,
      },
      { status: 503 }
    );
  }
}
