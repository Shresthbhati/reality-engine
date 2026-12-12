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
  // A malformed body is a client error (400), not a backend outage.
  let body: {
    bundle_path?: string;
    output_path?: string;
    max_tasks?: number;
    overwrite?: boolean;
  };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json(
      { error: "Request body must be valid JSON" },
      { status: 400 }
    );
  }

  try {
    const { bundle_path, output_path, max_tasks = 12, overwrite = false } = body;

    if (!bundle_path || !output_path) {
      return NextResponse.json(
        { error: "Missing required fields: bundle_path, output_path" },
        { status: 400 }
      );
    }
    
    const response = await backendFetch(`${BACKEND_URL}/api/sessions/mobile-tasks`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ bundle_path, output_path, max_tasks, overwrite }),
      signal: AbortSignal.timeout(30000),
    });

    const data = parseJson(await response.text());
    if (data === null) {
      return NextResponse.json(
        { error: response.ok ? "The Reality Engine API returned an empty or invalid body." : `Mobile tasks failed with HTTP ${response.status}` },
        { status: response.ok ? 502 : response.status }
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