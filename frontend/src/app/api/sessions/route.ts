import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendFetch } from "../../../lib/api/backend.ts";

/**
 * Thin proxy to the FastAPI contract `GET /api/sessions`
 * (apps/api/routes_sessions.py). The application API is the only source of
 * sessions.
 *
 * Shape contract: the backend returns `{"items": [...]}` on success and
 * FastAPI's `{"detail": "..."}` on error. This proxy therefore forwards the
 * backend body verbatim and never invents its own envelope.
 *
 * Previous behaviour synthesized `{error, sessions: [], count: 0}` on failure.
 * That envelope is a fabrication on two counts: it uses keys the backend
 * never emits (a consumer reading `data.sessions` gets `undefined` on the
 * success path), and it presents an empty list plus `count: 0` -- the exact
 * shape of "this user has no sessions" -- for what is actually a transport
 * failure. A UI that renders `sessions` would show an honest-looking empty
 * state instead of the outage. An unreachable backend is a 503 with a
 * reason, not a plausible empty result.
 */
function parseJson(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

export async function GET(request: NextRequest) {
  const worldId = new URL(request.url).searchParams.get("world_id");

  try {
    const query = worldId ? `?world_id=${encodeURIComponent(worldId)}` : "";
    const response = await backendFetch(`${BACKEND_URL}/api/sessions${query}`, {
      headers: { Accept: "application/json" },
      signal: AbortSignal.timeout(10000),
    });

    const data = parseJson(await response.text());

    if (!response.ok) {
      return NextResponse.json(
        data ?? { detail: `Session listing failed with HTTP ${response.status}` },
        { status: response.status }
      );
    }

    if (data === null) {
      // 200 with an empty or unparsable body is a broken backend, not "no sessions"
      return NextResponse.json(
        { detail: "The Reality Engine API returned an empty or invalid body for the session listing." },
        { status: 502 }
      );
    }
    return NextResponse.json(data);
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      {
        detail: `Failed to reach the Reality Engine API for sessions: ${message}`,
        available: false,
      },
      { status: 503 }
    );
  }
}

export async function POST(request: NextRequest) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ detail: "Request body must be valid JSON" }, { status: 400 });
  }

  try {
    const response = await backendFetch(`${BACKEND_URL}/api/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(15000),
    });

    const data = parseJson(await response.text());
    if (!response.ok) {
      return NextResponse.json(
        data ?? { detail: `Session creation failed with HTTP ${response.status}` },
        { status: response.status },
      );
    }

    if (data === null) {
      return NextResponse.json(
        { detail: "The Reality Engine API returned an empty or invalid body for session creation." },
        { status: 502 },
      );
    }

    return NextResponse.json(data, { status: response.status });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      {
        detail: `Failed to reach the Reality Engine API to create session: ${message}`,
        available: false,
      },
      { status: 503 },
    );
  }
}
