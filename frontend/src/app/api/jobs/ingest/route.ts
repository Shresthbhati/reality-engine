import { NextRequest, NextResponse } from "next/server";
import { BACKEND_URL, backendFetch } from "../../../../lib/api/backend.ts";

function parseJson(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

export async function POST(request: NextRequest) {
  // Parse the request body OUTSIDE the transport try/catch. A malformed body
  // is a client error (400), not a backend outage: reporting it as
  // "Failed to connect to backend" (503) tells the operator their API is down
  // when the request never left the browser.
  let body: { folder?: string; output?: string; seed?: string };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json(
      { error: "Request body must be valid JSON" },
      { status: 400 }
    );
  }

  try {
    const { folder, output, seed = "pkg" } = body;

    if (!folder || !output) {
      return NextResponse.json(
        { error: "Missing required fields: folder, output" },
        { status: 400 }
      );
    }
    
    const response = await backendFetch(`${BACKEND_URL}/api/jobs/ingest`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ folder, output, seed }),
      signal: AbortSignal.timeout(60000),
    });

    const raw = await response.text();
    const data = parseJson(raw);
    if (data === null) {
      if (!response.ok) {
        return NextResponse.json(
          { error: `Ingest job failed with HTTP ${response.status}` },
          { status: response.status }
        );
      }
      return NextResponse.json(
        { error: "The Reality Engine API returned an empty or invalid body for ingest job." },
        { status: 502 }
      );
    }
    return NextResponse.json(data, { status: response.status });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      { error: `Failed to connect to backend: ${message}` },
      { status: 503 }
    );
  }
}