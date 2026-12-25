import type { NextConfig } from "next";

// launch_ui.bat sets this in git worktrees, where node_modules is a symlink into the main checkout
// and Turbopack refuses symlinks that point outside its root.
const turbopackRoot = process.env.REALITY_TURBOPACK_ROOT;
// REALITY_DESKTOP=1 is set only by scripts/build_desktop.ps1: emits a self-contained server (.next/standalone) for the Electron app.
const desktop = process.env.REALITY_DESKTOP === "1";

// Spec 36 §2 "redirect" rows whose destination page exists and ignores no query it needs today.
// Temporary (permanent: false) until U520 / page-file deletion is owner-approved.
// Left out, add after the named card:
//   /results, /reports, /analysis   -> /deliveries            (UI08)
//   /team                           -> /settings?tab=team      (owner decision)
//   /sessions/[id]/map (?view=map)  target does not read view yet
//   /worlds/[id]/adoptions|proposals (?mode=review), /pipeline (?panel=timeline), /sites (?tab=sites)
//                                   targets do not read those queries yet (UI02)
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
].map((r) => ({ ...r, permanent: false }));

const nextConfig: NextConfig = {
  ...(turbopackRoot ? { turbopack: { root: turbopackRoot } } : {}),
  ...(desktop ? { output: "standalone" as const, outputFileTracingRoot: process.cwd() } : {}),
  async redirects() {
    return OLD_ROUTE_REDIRECTS;
  },
};

export default nextConfig;
