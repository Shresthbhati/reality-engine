/**
 * The uploads proxy must forward the browser's Origin: without REALITY_API_TOKEN the API refuses
 * cross-site requests by that header, and a proxy that drops it turns any web page into a local client.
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

async function forwardedHeaders(sent: Record<string, string>): Promise<Headers> {
  const { POST } = await import("../../src/app/api/uploads/route.ts");
  const request = new Request("http://localhost:3000/api/uploads", {
    method: "POST",
    headers: { "Content-Type": "multipart/form-data; boundary=b", ...sent },
    body: "--b--\r\n",
  });
  const original = globalThis.fetch;
  let seen = new Headers();
  globalThis.fetch = (async (_url: unknown, init?: RequestInit) => {
    seen = new Headers(init?.headers);
    return new Response(JSON.stringify({ evidence_id: "ev_1" }), { status: 201 });
  }) as typeof fetch;
  try {
    await POST(Object.assign(request, { nextUrl: new URL(request.url) }) as never);
  } finally {
    globalThis.fetch = original;
  }
  return seen;
}

test("the browser's Origin reaches the API", async () => {
  const headers = await forwardedHeaders({ Origin: "https://evil.example" });
  assert.equal(headers.get("origin"), "https://evil.example");
});

test("a non-browser client with no Origin gets none invented", async () => {
  assert.equal((await forwardedHeaders({})).get("origin"), null);
});
