/**
 * Focused regression tests for world thumbnail preview data flow & proxy compatibility:
 * - `toWorldRow` mapping of `thumbnail_url` -> `WorldRow.thumbnailUrl`
 * - `resolveApiUrl` across SSR, browser proxy, Electron `__REALITY_API_BASE__`, and absolute URLs
 * - Catch-all Next.js proxy forwarding `GET /api/worlds/:id/thumbnail?v=...` and 404 fallback status
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "next/server") {
      return { url: new URL("./next-server-stub.mjs", import.meta.url).href, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

const { toWorldRow } = await import("../../src/lib/api/adapters.ts");
const { relativeTime } = await import("../../src/lib/shell/shell-logic.ts");
const { resolveApiUrl } = await import("../../src/lib/api/client.ts");
const { GET: proxyGet } = await import("../../src/app/api/[...path]/route.ts");
const { runWithRequestPeer } = await import("../../src/lib/api/local-only.ts");
import type { WorldDto } from "../../src/lib/api/types.ts";

function makeWorldDto(overrides: Partial<WorldDto> = {}): WorldDto {
  return {
    id: "world-1",
    name: "Courtyard",
    description: null,
    status: "active",
    latitude: null,
    longitude: null,
    current_version_id: "ver-1",
    session_count: 2,
    created_at: "2026-12-01T10:00:00Z",
    ...overrides,
  };
}

test("toWorldRow preserves thumbnail_url and normalizes empty/missing values to null", () => {
  const withThumb = toWorldRow(
    makeWorldDto({ thumbnail_url: "/api/worlds/world-1/thumbnail?v=ver-1" }),
  );
  assert.equal(withThumb.thumbnailUrl, "/api/worlds/world-1/thumbnail?v=ver-1");

  const withoutThumb = toWorldRow(makeWorldDto({ thumbnail_url: null }));
  assert.equal(withoutThumb.thumbnailUrl, null);

  const omittedThumb = toWorldRow(makeWorldDto());
  assert.equal(omittedThumb.thumbnailUrl, null);

  const blankThumb = toWorldRow(makeWorldDto({ thumbnail_url: "   " }));
  assert.equal(blankThumb.thumbnailUrl, null);
});

test("resolveApiUrl handles empty, SSR, browser proxy, Electron base, and absolute URLs", () => {
  assert.equal(resolveApiUrl(null), null);
  assert.equal(resolveApiUrl(undefined), null);
  assert.equal(resolveApiUrl(""), null);
  assert.equal(resolveApiUrl("   "), null);

  assert.equal(
    resolveApiUrl("https://cdn.example.com/thumb.jpg"),
    "https://cdn.example.com/thumb.jpg",
  );
  assert.equal(resolveApiUrl("data:image/jpeg;base64,AAAA"), "data:image/jpeg;base64,AAAA");
  assert.equal(resolveApiUrl("blob:http://localhost:3000/123"), "blob:http://localhost:3000/123");

  // SSR: must stay relative so SSR HTML never bakes internal REALITY_BACKEND_URL into <img>
  const prevBackend = process.env.REALITY_BACKEND_URL;
  process.env.REALITY_BACKEND_URL = "http://127.0.0.1:8100";
  try {
    assert.equal(
      resolveApiUrl("/api/worlds/w-1/thumbnail?v=v1"),
      "/api/worlds/w-1/thumbnail?v=v1",
    );
  } finally {
    if (prevBackend === undefined) delete process.env.REALITY_BACKEND_URL;
    else process.env.REALITY_BACKEND_URL = prevBackend;
  }

  // Simulated browser & Electron environments
  const g = globalThis as { window?: { __REALITY_API_BASE__?: string } };
  const prevWindow = g.window;
  try {
    g.window = {};
    assert.equal(
      resolveApiUrl("/api/worlds/w-1/thumbnail?v=v1"),
      "/api/worlds/w-1/thumbnail?v=v1",
    );

    g.window = { __REALITY_API_BASE__: "http://127.0.0.1:45678/" };
    assert.equal(
      resolveApiUrl("/api/worlds/w-1/thumbnail?v=v1"),
      "http://127.0.0.1:45678/api/worlds/w-1/thumbnail?v=v1",
    );
  } finally {
    if (prevWindow === undefined) delete g.window;
    else g.window = prevWindow;
  }
});

test("catch-all proxy forwards /api/worlds/:id/thumbnail?v=... and preserves image headers or 404", async () => {
  const realFetch = globalThis.fetch;
  let requestedUrl = "";
  const jpegBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0]);

  try {
    globalThis.fetch = (async (input: string | URL | Request) => {
      requestedUrl = String(input);
      return new Response(jpegBytes, {
        status: 200,
        headers: {
          "Content-Type": "image/jpeg",
          "Cache-Control": "private, max-age=3600",
        },
      });
    }) as typeof globalThis.fetch;

    const url = new URL("http://localhost:3000/api/worlds/world-1/thumbnail?v=ver-2");
    const req = {
      method: "GET",
      url: url.toString(),
      nextUrl: url,
      headers: new Headers({ host: "localhost:3000" }),
      signal: new AbortController().signal,
    } as unknown as import("next/server").NextRequest;

    const res = await runWithRequestPeer(
      {
        peerIp: "127.0.0.1",
        rawForwardedFor: null,
        rawRealIp: null,
        rawForwarded: null,
        rawForwardedHost: null,
        rawCfConnectingIp: null,
        rawTrueClientIp: null,
      },
      () => proxyGet(req, { params: Promise.resolve({ path: ["worlds", "world-1", "thumbnail"] }) }),
    );

    assert.equal(res.status, 200);
    assert.equal(requestedUrl, "http://localhost:8100/api/worlds/world-1/thumbnail?v=ver-2");
    assert.equal(res.headers.get("content-type"), "image/jpeg");
    assert.equal(res.headers.get("cache-control"), "private, max-age=3600");
    assert.deepEqual(new Uint8Array(await res.arrayBuffer()), jpegBytes);

    // 404 from backend propagates cleanly so <img> triggers onError fallback
    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ detail: "No thumbnail" }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      })) as typeof globalThis.fetch;

    const notFoundRes = await runWithRequestPeer(
      {
        peerIp: "127.0.0.1",
        rawForwardedFor: null,
        rawRealIp: null,
        rawForwarded: null,
        rawForwardedHost: null,
        rawCfConnectingIp: null,
        rawTrueClientIp: null,
      },
      () => proxyGet(req, { params: Promise.resolve({ path: ["worlds", "world-1", "thumbnail"] }) }),
    );
    assert.equal(notFoundRes.status, 404);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("a world row keeps a timestamp Home can read", () => {
  const row = toWorldRow(makeWorldDto({ updated_at: "2026-10-18T10:00:00+00:00" }));
  assert.equal(relativeTime(row.updatedAt, Date.parse("2026-10-18T12:00:00Z")), "2 hours ago");
});
