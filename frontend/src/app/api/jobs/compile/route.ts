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
  // A malformed body is a client error (400), not a backend outage. Parsing it
  // inside the transport try would report it as "Failed to connect to
  // backend" (503) and wrongly suggest the API is down.
  let body: {
    dataset_path?: string;
    output_path?: string;
    colmap_binary?: string;
    no_depth?: boolean;
    no_mesh?: boolean;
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
    const { dataset_path, output_path, colmap_binary = "colmap", no_depth = false, no_mesh = false } = body;

    if (!dataset_path) {
      return NextResponse.json(
        { error: "Missing required field: dataset_path" },
        { status: 400 }
      );
    }
    
    const response = await backendFetch(`${BACKEND_URL}/api/jobs/compile`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ dataset_path, output_path, colmap_binary, no_depth, no_mesh }),
      signal: AbortSignal.timeout(300000), // 5 minutes for full compile
    });

    const raw = await response.text();
    const data = parseJson(raw);
    if (data === null) {
      if (!response.ok) {
        return NextResponse.json(
          { error: `Compile job failed with HTTP ${response.status}` },
          { status: response.status }
        );
      }
      return NextResponse.json(
        { error: "The Reality Engine API returned an empty or invalid body for compile job." },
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