import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendFetch } from "../../../../lib/api/backend.ts";

export const dynamic = "force-dynamic";

/**
 * Explicit proxy for `GET /api/evidence/quality`.
 *
 * Without this file, Next.js App Router matches `/api/evidence/[evidenceId]/route.ts`
 * (which only exports `DELETE`) and responds with HTTP 405 before reaching `[...path]`.
 */
export async function GET(request: NextRequest): Promise<Response> {
  const target = `${BACKEND_URL}/api/evidence/quality${request.nextUrl.search}`;
  try {
    const res = await backendFetch(target, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: request.signal,
    });
    const text = await res.text();
    return new Response(text, {
      status: res.status,
      headers: { "Content-Type": res.headers.get("Content-Type") || "application/json" },
    });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      { detail: `Failed to reach the Reality Engine API: ${message}`, available: false },
      { status: 503 },
    );
  }
}
