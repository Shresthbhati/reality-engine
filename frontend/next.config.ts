import type { NextConfig } from "next";

// launch_ui.bat sets this in git worktrees, where node_modules is a symlink into the main checkout
// and Turbopack refuses symlinks that point outside its root.
const turbopackRoot = process.env.REALITY_TURBOPACK_ROOT;
// REALITY_DESKTOP=1 is set only by scripts/build_desktop.ps1: emits a self-contained server (.next/standalone) for the Electron app.
const desktop = process.env.REALITY_DESKTOP === "1";

// Spec 36 §2 "redirect" rows whose destination page exists and ignores no query it needs. Temporary (307) until U520.
// Left out, add after the named card:
//   /team                                  its e2e test expects 404, owner decision needed
//   /sessions/:id/map (?view=map)          target does not read view yet
//   /worlds/:id/adoptions, /proposals (?mode=review), /worlds/:id/pipeline (?panel=timeline)   UI02
//   /sites (?tab=sites)                    target does not read tab yet, UI02
const OLD_ROUTE_REDIRECTS = [
  { source: "/reconstruct", destination: "/capture" },
  { source: "/sessions/new", destination: "/capture" },
  { source: "/sessions", destination: "/" },
  { source: "/activity", destination: "/" },
  { source: "/evidence", destination: "/" },
  { source: "/m/sessions", destination: "/m" },
  { source: "/m/worlds", destination: "/m" },
  { source: "/m/evidence", destination: "/m" },
  { source: "/m/team", destination: "/m" },
  { source: "/m/more", destination: "/m" },
  { source: "/results", destination: "/deliveries" },
  { source: "/results/:id", destination: "/deliveries" },
  { source: "/reports", destination: "/deliveries" },
  { source: "/reports/new", destination: "/deliveries" },
  { source: "/reports/:id", destination: "/deliveries?report=:id" },
  { source: "/reports/:id/edit", destination: "/deliveries?report=:id" },
  { source: "/analysis", destination: "/deliveries" },
  { source: "/analysis/new", destination: "/deliveries" },
  { source: "/analysis/:id", destination: "/deliveries" },
].map((r) => ({ ...r, permanent: false }));

const nextConfig: NextConfig = {
  ...(turbopackRoot ? { turbopack: { root: turbopackRoot } } : {}),
  ...(desktop ? { output: "standalone" as const, outputFileTracingRoot: process.cwd() } : {}),
  async redirects() {
    return OLD_ROUTE_REDIRECTS;
  },
};

export default nextConfig;
