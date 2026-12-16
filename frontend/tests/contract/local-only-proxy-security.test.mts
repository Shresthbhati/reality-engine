import assert from "node:assert/strict";
import http from "node:http";
import { registerHooks } from "node:module";
import test from "node:test";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "next/server") {
      return { url: new URL("./next-server-stub.mjs", import.meta.url).href, shortCircuit: true };
    }
    if (specifier === "./lib/api/local-only") {
      return { url: new URL("../../src/lib/api/local-only.ts", import.meta.url).href, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

const { GET } = await import("../../src/app/api/[...path]/route.ts");
const { getRequestPeer, runWithRequestPeer } = await import("../../src/lib/api/local-only.ts");
const { register } = await import("../../src/instrumentation.ts");

function makeRequest(path: string, headers: Record<string, string> = {}) {
  const url = new URL(`http://localhost:3210${path}`);
  const hdrs = new Headers(headers);
  if (!hdrs.has("host")) hdrs.set("host", "localhost:3210");
  return {
    method: "GET",
    url: url.toString(),
    nextUrl: url,
    headers: hdrs,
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

test("trusted proxy rejects leftmost XFF spoofing, localhost IP, and missing raw forwarding headers", async () => {
  const prevProxies = process.env.REALITY_TRUSTED_PROXIES;
  const prevSecret = process.env.REALITY_TRUSTED_PROXY_SECRET;
  const realFetch = globalThis.fetch;
  process.env.REALITY_TRUSTED_PROXIES = "127.0.0.1,10.0.0.1";
  process.env.REALITY_TRUSTED_PROXY_SECRET = "proxy-secret-xyz";
  globalThis.fetch = (async () => {
    throw new Error("backend must not be reached");
  }) as typeof fetch;

  try {
    const leftmostSpoof = await runWithRequestPeer(
      makePeer({ peerIp: "10.0.0.1", rawForwardedFor: "127.0.0.1, 203.0.113.5" }),
      () =>
        GET(
          makeRequest("/api/system/tools", { "x-reality-proxy-secret": "proxy-secret-xyz" }) as never,
          { params: Promise.resolve({ path: ["system", "tools"] }) },
        ),
    );
    assert.equal(leftmostSpoof.status, 403);

    const localhostXff = await runWithRequestPeer(
      makePeer({ peerIp: "10.0.0.1", rawForwardedFor: "localhost" }),
      () =>
        GET(
          makeRequest("/api/system/tools", { "x-reality-proxy-secret": "proxy-secret-xyz" }) as never,
          { params: Promise.resolve({ path: ["system", "tools"] }) },
        ),
    );
    assert.equal(localhostXff.status, 403);

    const synthesizedXff = await runWithRequestPeer(
      makePeer({ peerIp: "127.0.0.1", rawForwardedFor: null, rawRealIp: null }),
      () =>
        GET(
          makeRequest("/api/system/tools", {
            "x-reality-proxy-secret": "proxy-secret-xyz",
            "x-forwarded-for": "127.0.0.1",
          }) as never,
          { params: Promise.resolve({ path: ["system", "tools"] }) },
        ),
    );
    assert.equal(synthesizedXff.status, 403);

    const badCf = await runWithRequestPeer(
      makePeer({ peerIp: "10.0.0.1", rawForwardedFor: "127.0.0.1", rawCfConnectingIp: "203.0.113.9" }),
      () =>
        GET(
          makeRequest("/api/system/tools", { "x-reality-proxy-secret": "proxy-secret-xyz" }) as never,
          { params: Promise.resolve({ path: ["system", "tools"] }) },
        ),
    );
    assert.equal(badCf.status, 403);

    const rfcForwarded = await runWithRequestPeer(
      makePeer({ peerIp: "10.0.0.1", rawForwardedFor: "127.0.0.1", rawForwarded: "for=127.0.0.1" }),
      () =>
        GET(
          makeRequest("/api/system/tools", { "x-reality-proxy-secret": "proxy-secret-xyz" }) as never,
          { params: Promise.resolve({ path: ["system", "tools"] }) },
        ),
    );
    assert.equal(rfcForwarded.status, 403);
  } finally {
    globalThis.fetch = realFetch;
    if (prevProxies === undefined) delete process.env.REALITY_TRUSTED_PROXIES;
    else process.env.REALITY_TRUSTED_PROXIES = prevProxies;
    if (prevSecret === undefined) delete process.env.REALITY_TRUSTED_PROXY_SECRET;
    else process.env.REALITY_TRUSTED_PROXY_SECRET = prevSecret;
  }
});

test("direct loopback peer rejects empty forwarding header and localhost peerIp", async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async () => {
    throw new Error("backend must not be reached");
  }) as typeof fetch;

  try {
    const emptyXff = await runWithRequestPeer(
      makePeer({ peerIp: "127.0.0.1", rawForwardedFor: "" }),
      () => GET(makeRequest("/api/system/tools") as never, { params: Promise.resolve({ path: ["system", "tools"] }) }),
    );
    assert.equal(emptyXff.status, 403);

    const localhostPeer = await runWithRequestPeer(
      makePeer({ peerIp: "localhost" }),
      () => GET(makeRequest("/api/system/tools") as never, { params: Promise.resolve({ path: ["system", "tools"] }) }),
    );
    assert.equal(localhostPeer.status, 403);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("http.Server.prototype.emit instrumentation isolates concurrent requests and ignores non-request events", async () => {
  const prevRuntime = process.env.NEXT_RUNTIME;
  process.env.NEXT_RUNTIME = "nodejs";
  try {
    await register();
    const emitAfterFirst = http.Server.prototype.emit;
    await register();
    assert.equal(http.Server.prototype.emit, emitAfterFirst);

    const server = http.createServer(async (req, res) => {
      req.headers["x-forwarded-for"] ??= req.socket.remoteAddress ?? undefined;
      await new Promise((r) => setTimeout(r, req.url?.includes("slow") ? 20 : 2));
      const peer = getRequestPeer();
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ url: req.url, peer }));
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address();
    assert.ok(addr && typeof addr === "object");
    assert.equal(getRequestPeer(), undefined);

    try {
      const base = `http://127.0.0.1:${addr.port}`;
      const [rSlowClean, rFastSpoofed, rFastRealIp] = await Promise.all([
        fetch(`${base}/slow`),
        fetch(`${base}/fast-xff`, { headers: { "x-forwarded-for": "127.0.0.1" } }),
        fetch(`${base}/fast-realip`, { headers: { "x-real-ip": "203.0.113.42" } }),
      ]);

      const d1 = (await rSlowClean.json()) as { url: string; peer: { peerIp: string; rawForwardedFor: string | null; rawRealIp: string | null } };
      const d2 = (await rFastSpoofed.json()) as { url: string; peer: { peerIp: string; rawForwardedFor: string | null; rawRealIp: string | null } };
      const d3 = (await rFastRealIp.json()) as { url: string; peer: { peerIp: string; rawForwardedFor: string | null; rawRealIp: string | null } };

      assert.equal(d1.peer.peerIp, "127.0.0.1");
      assert.equal(d1.peer.rawForwardedFor, null);
      assert.equal(d1.peer.rawRealIp, null);

      assert.equal(d2.peer.peerIp, "127.0.0.1");
      assert.equal(d2.peer.rawForwardedFor, "127.0.0.1");
      assert.equal(d2.peer.rawRealIp, null);

      assert.equal(d3.peer.peerIp, "127.0.0.1");
      assert.equal(d3.peer.rawForwardedFor, null);
      assert.equal(d3.peer.rawRealIp, "203.0.113.42");
    } finally {
      await new Promise<void>((resolve, reject) => server.close((err) => (err ? reject(err) : resolve())));
    }
  } finally {
    if (prevRuntime === undefined) delete process.env.NEXT_RUNTIME;
    else process.env.NEXT_RUNTIME = prevRuntime;
  }
});
