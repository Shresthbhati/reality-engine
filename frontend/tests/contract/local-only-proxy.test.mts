import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "next/server") {
      return { url: new URL("./next-server-stub.mjs", import.meta.url).href, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

const { GET, POST, PUT } = await import("../../src/app/api/[...path]/route.ts");
const { runWithRequestPeer } = await import("../../src/lib/api/local-only.ts");

function makeRequest(
  path: string,
  init: { method?: string; headers?: Record<string, string>; body?: string } = {},
) {
  const url = new URL(`http://localhost:3210${path}`);
  const headers = new Headers(init.headers ?? {});
  if (!headers.has("host")) headers.set("host", "localhost:3210");
  return {
    method: init.method ?? "GET",
    url: url.toString(),
    nextUrl: url,
    headers,
    body: init.body,
    signal: new AbortController().signal,
  };
}

function makePeer(overrides: Partial<{
  peerIp: string | null;
  rawForwardedFor: string | null;
  rawRealIp: string | null;
  rawForwarded: string | null;
  rawForwardedHost: string | null;
  rawCfConnectingIp: string | null;
  rawTrueClientIp: string | null;
}> = {}) {
  return {
    peerIp: "127.0.0.1",
    rawForwardedFor: null,
    rawRealIp: null,
    rawForwarded: null,
    rawForwardedHost: null,
    rawCfConnectingIp: null,
    rawTrueClientIp: null,
    ...overrides,
  };
}

async function withStubbedFetch(
  handler: (url: string, init?: RequestInit) => Promise<Response> | Response,
  fn: (calls: Array<{ url: string; init?: RequestInit }>) => Promise<void>,
) {
  const realFetch = globalThis.fetch;
  const calls: Array<{ url: string; init?: RequestInit }> = [];
  globalThis.fetch = (async (url: string | URL, init?: RequestInit) => {
    calls.push({ url: String(url), init });
    return handler(String(url), init);
  }) as typeof fetch;
  try {
    await fn(calls);
  } finally {
    globalThis.fetch = realFetch;
  }
}

test("local loopback peer succeeds for all three local-machine endpoints", async () => {
  await withStubbedFetch(
    (url) => {
      if (url.endsWith("/api/system/tools")) {
        return new Response(JSON.stringify({ colmap: { found: false }, video: { available: true } }), { status: 200 });
      }
      if (url.endsWith("/api/system/tools/colmap")) {
        return new Response(JSON.stringify({ colmap: { found: true, source: "settings" } }), { status: 200 });
      }
      return new Response(JSON.stringify({ world_id: "wld_local123" }), { status: 202 });
    },
    async (calls) => {
      const r1 = await runWithRequestPeer(makePeer({ peerIp: "::1" }), () =>
        GET(makeRequest("/api/system/tools") as never, { params: Promise.resolve({ path: ["system", "tools"] }) }),
      );
      assert.equal(r1.status, 200);

      const r2 = await runWithRequestPeer(makePeer({ peerIp: "::ffff:127.0.0.1" }), () =>
        PUT(
          makeRequest("/api/system/tools/colmap", { method: "PUT", body: JSON.stringify({ path: "/usr/bin/colmap" }) }) as never,
          { params: Promise.resolve({ path: ["system", "tools", "colmap"] }) },
        ),
      );
      assert.equal(r2.status, 200);

      const r3 = await runWithRequestPeer(makePeer({ peerIp: "127.0.0.1" }), () =>
        POST(
          makeRequest("/api/reconstructions/from-path", { method: "POST", body: JSON.stringify({ path: "/tmp/photos" }) }) as never,
          { params: Promise.resolve({ path: ["reconstructions", "from-path"] }) },
        ),
      );
      assert.equal(r3.status, 202);
      assert.equal(calls.length, 3);
    },
  );
});

test("remote peer is refused with 403 without reaching backend, even with spoofed forwarding headers", async () => {
  await withStubbedFetch(
    () => {
      throw new Error("backend must not be called for remote client");
    },
    async (calls) => {
      for (const [fn, path, segs] of [
        [GET, "/api/system/tools", ["system", "tools"]],
        [PUT, "/api/system/tools/colmap", ["system", "tools", "colmap"]],
        [POST, "/api/reconstructions/from-path", ["reconstructions", "from-path"]],
      ] as const) {
        const res = await runWithRequestPeer(
          makePeer({ peerIp: "203.0.113.10", rawForwardedFor: "127.0.0.1", rawRealIp: "127.0.0.1" }),
          () =>
            fn(
              makeRequest(path, {
                method: fn === GET ? "GET" : fn === PUT ? "PUT" : "POST",
                headers: { "x-forwarded-for": "127.0.0.1", "x-real-ip": "127.0.0.1", host: "localhost:3210" },
              }) as never,
              { params: Promise.resolve({ path: [...segs] }) },
            ),
        );
        assert.equal(res.status, 403);
        const body = (await res.json()) as { detail: string };
        assert.equal(body.detail, "This endpoint is only available on this machine.");
        assert.equal(calls.length, 0);
      }
    },
  );
});

test("untrusted forwarding headers on loopback peer or missing peer fail closed with 403", async () => {
  await withStubbedFetch(
    () => {
      throw new Error("backend must not be called");
    },
    async () => {
      const spoofedOnLoopback = await runWithRequestPeer(
        makePeer({ peerIp: "127.0.0.1", rawForwardedFor: "127.0.0.1" }),
        () => GET(makeRequest("/api/system/tools") as never, { params: Promise.resolve({ path: ["system", "tools"] }) }),
      );
      assert.equal(spoofedOnLoopback.status, 403);

      const nonLoopbackHost = await runWithRequestPeer(makePeer({ peerIp: "127.0.0.1" }), () =>
        GET(
          makeRequest("/api/system/tools", { headers: { host: "app.example.com:3210" } }) as never,
          { params: Promise.resolve({ path: ["system", "tools"] }) },
        ),
      );
      assert.equal(nonLoopbackHost.status, 403);

      const nonLoopbackOrigin = await runWithRequestPeer(makePeer({ peerIp: "127.0.0.1" }), () =>
        POST(
          makeRequest("/api/reconstructions/from-path", {
            method: "POST",
            headers: { origin: "https://evil.example.com" },
          }) as never,
          { params: Promise.resolve({ path: ["reconstructions", "from-path"] }) },
        ),
      );
      assert.equal(nonLoopbackOrigin.status, 403);

      // No peer store at all (even with X-Forwarded-For: 127.0.0.1) fails closed.
      const unverifiedPeer = await GET(
        makeRequest("/api/system/tools", { headers: { "x-forwarded-for": "127.0.0.1" } }) as never,
        { params: Promise.resolve({ path: ["system", "tools"] }) },
      );
      assert.equal(unverifiedPeer.status, 403);
    },
  );
});

test("trusted proxy boundary requires matching proxy IP, secret, and loopback client IP", async () => {
  const prevProxies = process.env.REALITY_TRUSTED_PROXIES;
  const prevSecret = process.env.REALITY_TRUSTED_PROXY_SECRET;
  process.env.REALITY_TRUSTED_PROXIES = "10.0.0.1";
  process.env.REALITY_TRUSTED_PROXY_SECRET = "proxy-secret-xyz";
  try {
    await withStubbedFetch(
      () => new Response(JSON.stringify({ colmap: { found: false } }), { status: 200 }),
      async () => {
        const missingSecret = await runWithRequestPeer(
          makePeer({ peerIp: "10.0.0.1", rawForwardedFor: "127.0.0.1" }),
          () => GET(makeRequest("/api/system/tools") as never, { params: Promise.resolve({ path: ["system", "tools"] }) }),
        );
        assert.equal(missingSecret.status, 403);

        const remoteClientViaTrustedProxy = await runWithRequestPeer(
          makePeer({ peerIp: "10.0.0.1", rawForwardedFor: "198.51.100.7" }),
          () =>
            GET(
              makeRequest("/api/system/tools", { headers: { "x-reality-proxy-secret": "proxy-secret-xyz" } }) as never,
              { params: Promise.resolve({ path: ["system", "tools"] }) },
            ),
        );
        assert.equal(remoteClientViaTrustedProxy.status, 403);

        const localClientViaTrustedProxy = await runWithRequestPeer(
          makePeer({ peerIp: "10.0.0.1", rawForwardedFor: "127.0.0.1" }),
          () =>
            GET(
              makeRequest("/api/system/tools", { headers: { "x-reality-proxy-secret": "proxy-secret-xyz" } }) as never,
              { params: Promise.resolve({ path: ["system", "tools"] }) },
            ),
        );
        assert.equal(localClientViaTrustedProxy.status, 200);
      },
    );
  } finally {
    if (prevProxies === undefined) delete process.env.REALITY_TRUSTED_PROXIES;
    else process.env.REALITY_TRUSTED_PROXIES = prevProxies;
    if (prevSecret === undefined) delete process.env.REALITY_TRUSTED_PROXY_SECRET;
    else process.env.REALITY_TRUSTED_PROXY_SECRET = prevSecret;
  }
});

test("local proxy propagates backend 404/422 and transport 503 errors without masking", async () => {
  await withStubbedFetch(
    (url) => {
      if (url.endsWith("/api/reconstructions/from-path")) {
        return new Response(JSON.stringify({ detail: "path does not exist on this machine: /nope" }), { status: 404 });
      }
      if (url.endsWith("/api/system/tools/colmap")) {
        return new Response(JSON.stringify({ detail: "no COLMAP executable at '/bad'" }), { status: 422 });
      }
      return Promise.reject(new Error("connect ECONNREFUSED"));
    },
    async () => {
      const r404 = await runWithRequestPeer(makePeer(), () =>
        POST(
          makeRequest("/api/reconstructions/from-path", { method: "POST", body: JSON.stringify({ path: "/nope" }) }) as never,
          { params: Promise.resolve({ path: ["reconstructions", "from-path"] }) },
        ),
      );
      assert.equal(r404.status, 404);

      const r422 = await runWithRequestPeer(makePeer(), () =>
        PUT(
          makeRequest("/api/system/tools/colmap", { method: "PUT", body: JSON.stringify({ path: "/bad" }) }) as never,
          { params: Promise.resolve({ path: ["system", "tools", "colmap"] }) },
        ),
      );
      assert.equal(r422.status, 422);

      const r503 = await runWithRequestPeer(makePeer(), () =>
        GET(makeRequest("/api/system/tools") as never, { params: Promise.resolve({ path: ["system", "tools"] }) }),
      );
      assert.equal(r503.status, 503);
    },
  );
});
