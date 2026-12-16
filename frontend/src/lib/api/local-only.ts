import { AsyncLocalStorage } from "node:async_hooks";
import { timingSafeEqual } from "node:crypto";
import { NextRequest, NextResponse } from "next/server";

export interface RequestPeerInfo {
  /** True TCP socket peer address from Node's http.IncomingMessage, before any header parsing. */
  peerIp: string | null;
  /** Raw incoming forwarding headers captured before Next.js base-server applies `??=`. */
  rawForwardedFor: string | null;
  rawRealIp: string | null;
  rawForwarded: string | null;
  rawForwardedHost: string | null;
  rawCfConnectingIp: string | null;
  rawTrueClientIp: string | null;
}

const PEER_STORAGE_KEY = "__reRequestPeerStorage";

function getPeerStorage(): AsyncLocalStorage<RequestPeerInfo> {
  const g = globalThis as Record<string, unknown>;
  if (!g[PEER_STORAGE_KEY]) {
    g[PEER_STORAGE_KEY] = new AsyncLocalStorage<RequestPeerInfo>();
  }
  return g[PEER_STORAGE_KEY] as AsyncLocalStorage<RequestPeerInfo>;
}

export function runWithRequestPeer<T>(peer: RequestPeerInfo, fn: () => T): T {
  return getPeerStorage().run(peer, fn);
}

export function getRequestPeer(): RequestPeerInfo | undefined {
  return getPeerStorage().getStore();
}

export const LOCAL_ONLY_API_PATHS = new Set<string>([
  "/api/reconstructions/from-path",
  "/api/system/tools",
  "/api/system/tools/colmap",
]);

export function normalizeApiPath(pathname: string): string {
  const collapsed = pathname.replace(/\/{2,}/g, "/");
  return collapsed.length > 1 && collapsed.endsWith("/") ? collapsed.slice(0, -1) : collapsed;
}

export function isLocalOnlyApiPath(pathname: string): boolean {
  return LOCAL_ONLY_API_PATHS.has(normalizeApiPath(pathname));
}

/** Normalize IPv4-mapped IPv6 addresses like `::ffff:127.0.0.1` and strip zone IDs. */
export function normalizeIp(raw: string | null | undefined): string {
  if (!raw) return "";
  let ip = raw.trim().toLowerCase();
  if (ip.startsWith("[") && ip.endsWith("]")) ip = ip.slice(1, -1);
  const zoneIdx = ip.indexOf("%");
  if (zoneIdx !== -1) ip = ip.slice(0, zoneIdx);
  if (ip.startsWith("::ffff:")) ip = ip.slice(7);
  return ip;
}

export function isLoopbackIp(raw: string | null | undefined): boolean {
  const ip = normalizeIp(raw);
  return ip === "127.0.0.1" || ip === "::1" || ip === "localhost";
}

function hostnameFromHostHeader(hostHeader: string | null): string {
  if (!hostHeader) return "";
  const trimmed = hostHeader.trim().toLowerCase();
  if (trimmed.startsWith("[")) {
    const end = trimmed.indexOf("]");
    return end === -1 ? "" : trimmed.slice(1, end);
  }
  const colon = trimmed.indexOf(":");
  return colon === -1 ? trimmed : trimmed.slice(0, colon);
}

function hostnameFromOrigin(originHeader: string | null): string {
  if (!originHeader) return "";
  try {
    return new URL(originHeader).hostname.toLowerCase();
  } catch {
    return "__invalid__";
  }
}

function parseTrustedProxies(): Set<string> {
  const raw = process.env.REALITY_TRUSTED_PROXIES || "";
  return new Set(
    raw
      .split(",")
      .map((s) => normalizeIp(s))
      .filter(Boolean),
  );
}

function secretMatches(provided: string | null, expected: string): boolean {
  if (!provided) return false;
  const a = Buffer.from(provided, "utf8");
  const b = Buffer.from(expected, "utf8");
  return a.length === b.length && timingSafeEqual(a, b);
}

function parseForwardedForList(header: string | null): string[] {
  if (!header) return [];
  return header
    .split(",")
    .map((part) => normalizeIp(part))
    .filter(Boolean);
}

export interface LocalMachineCheckResult {
  allowed: boolean;
  reason: string;
}

/**
 * Verify that an incoming request to a machine-local API route genuinely originates
 * from this machine, without trusting spoofable forwarded headers.
 */
export function checkLocalMachineRequest(request: NextRequest): LocalMachineCheckResult {
  if (process.env.REALITY_ALLOW_LOCAL_MACHINE === "0" || process.env.REALITY_REMOTE_MODE === "1") {
    return { allowed: false, reason: "local-machine endpoints are disabled in remote mode" };
  }

  const hostName = hostnameFromHostHeader(request.headers.get("host"));
  if (hostName && !isLoopbackIp(hostName)) {
    return { allowed: false, reason: `non-loopback Host header (${hostName})` };
  }

  const originHeader = request.headers.get("origin");
  if (originHeader) {
    const originHost = hostnameFromOrigin(originHeader);
    if (!isLoopbackIp(originHost)) {
      return { allowed: false, reason: `non-loopback Origin header (${originHost})` };
    }
  }

  const peer = getRequestPeer();
  if (!peer || !peer.peerIp) {
    // Fail closed when the Node HTTP socket peer is unavailable: never fall back to trusting X-Forwarded-For.
    return { allowed: false, reason: "unverified socket peer" };
  }

  const trustedProxies = parseTrustedProxies();
  const proxySecret = (process.env.REALITY_TRUSTED_PROXY_SECRET || "").trim();
  const isTrustedProxyPeer =
    trustedProxies.has(normalizeIp(peer.peerIp)) &&
    (!proxySecret || secretMatches(request.headers.get("x-reality-proxy-secret"), proxySecret));

  if (isTrustedProxyPeer) {
    // Only when the immediate TCP peer is an explicitly trusted (and secret-authenticated, if configured) proxy
    // do we inspect forwarding headers, and even then the client IP must be loopback.
    const xff = parseForwardedForList(peer.rawForwardedFor ?? request.headers.get("x-forwarded-for"));
    const xRealIp = peer.rawRealIp ?? request.headers.get("x-real-ip");
    const clientIp = xff[0] ?? (xRealIp ? normalizeIp(xRealIp) : "");
    if (!clientIp || !isLoopbackIp(clientIp)) {
      return { allowed: false, reason: "forwarded client is not loopback" };
    }
    if (peer.rawForwardedHost && !isLoopbackIp(hostnameFromHostHeader(peer.rawForwardedHost))) {
      return { allowed: false, reason: "forwarded host is not loopback" };
    }
    return { allowed: true, reason: "trusted proxy loopback client" };
  }

  // No validated trusted proxy: require direct loopback TCP peer AND zero client-supplied forwarding headers.
  if (!isLoopbackIp(peer.peerIp)) {
    return { allowed: false, reason: `non-loopback peer (${normalizeIp(peer.peerIp)})` };
  }

  const hasUntrustedForwarding = Boolean(
    peer.rawForwardedFor ||
      peer.rawRealIp ||
      peer.rawForwarded ||
      peer.rawForwardedHost ||
      peer.rawCfConnectingIp ||
      peer.rawTrueClientIp,
  );
  if (hasUntrustedForwarding) {
    return { allowed: false, reason: "untrusted forwarding headers present on local-only request" };
  }

  return { allowed: true, reason: "direct loopback peer" };
}

export function assertLocalMachineRequest(request: NextRequest, pathname: string): NextResponse | null {
  if (!isLocalOnlyApiPath(pathname)) return null;
  const check = checkLocalMachineRequest(request);
  if (check.allowed) return null;
  return NextResponse.json(
    { detail: "This endpoint is only available on this machine." },
    { status: 403 },
  );
}
