export async function register(): Promise<void> {
  // A positive block, not an early return: only then does webpack leave node:* out of the edge build.
  if (process.env.NEXT_RUNTIME === "nodejs") {
    const http = await import("node:http");
    const { runWithRequestPeer } = await import("./lib/api/local-only");

    const PATCHED = Symbol.for("reality.engine.httpServerPeerPatched");
    const proto = http.Server.prototype as unknown as Record<symbol, boolean> & {
      emit: (event: string | symbol, ...args: unknown[]) => boolean;
    };
    if (proto[PATCHED]) return;
    proto[PATCHED] = true;

    const origEmit = proto.emit;
    proto.emit = function patchedEmit(this: unknown, event: string | symbol, ...args: unknown[]): boolean {
      if (event !== "request" || !args[0] || typeof args[0] !== "object") {
        return origEmit.call(this, event, ...args);
      }
      const req = args[0] as {
        socket?: { remoteAddress?: string };
        headers?: Record<string, string | string[] | undefined>;
      };
      const hdr = (name: string): string | null => {
        const val = req.headers?.[name];
        if (Array.isArray(val)) return val.join(", ");
        return typeof val === "string" ? val : null;
      };
      return runWithRequestPeer(
        {
          peerIp: req.socket?.remoteAddress ?? null,
          rawForwardedFor: hdr("x-forwarded-for"),
          rawRealIp: hdr("x-real-ip"),
          rawForwarded: hdr("forwarded"),
          rawForwardedHost: hdr("x-forwarded-host"),
          rawCfConnectingIp: hdr("cf-connecting-ip"),
          rawTrueClientIp: hdr("true-client-ip"),
        },
        () => origEmit.call(this, event, ...args),
      );
    };
  }
}
