import { test, expect } from "@playwright/test";
import { seed, visit } from "./support";

const { worldId } = seed();

// Every page.tsx under src/app/(desktop) that needs no dynamic id, plus the seeded-world ones.
const ROUTES = [
  "/",
  "/worlds",
  "/worlds/new",
  `/worlds/${worldId}`,
  `/worlds/${worldId}/adoptions`,
  `/worlds/${worldId}/pipeline`,
  "/sessions",
  "/sessions/new",
  "/evidence",
  "/reconstruct",
  "/activity",
  "/settings",
];

// Backend-less screens: their layout 404s unless the build sets NEXT_PUBLIC_SHOW_UNFINISHED=1 (lib/unfinished.ts).
const GATED = ["/team"];

for (const route of GATED) {
  test(`unfinished route ${route} is not served`, async ({ page }) => {
    test.skip(process.env.NEXT_PUBLIC_SHOW_UNFINISHED === "1", "build exposes unfinished routes");
    const res = await page.goto(route);
    expect(res?.status()).toBe(404);
  });
}

for (const route of ROUTES) {
  test(`route ${route.replace(worldId, "<seeded>")} loads healthy`, async ({ page }) => {
    const bag = await visit(page, route);
    // Settle: the shell footer reports the API state once the first poll answers.
    await expect(page.locator("footer").getByRole("status")).toContainText(/Online|Offline/);
    expect(bag.errors, `uncaught errors / console.error on ${route}`).toEqual([]);
  });
}

// Spec 36 §2, rows marked "redirect" whose destination exists and reads no query it needs today.
// Left out (see next.config.ts): /team, and every row with ?mode / ?panel / ?view / ?tab.
const REDIRECTS: Array<[string, string]> = [
  ["/reconstruct", "/capture"],
  ["/sessions/new", "/capture"],
  ["/sessions", "/"],
  ["/activity", "/"],
  ["/evidence", "/"],
  ["/m/sessions", "/m"],
  ["/m/worlds", "/m"],
  ["/m/evidence", "/m"],
  ["/m/team", "/m"],
  ["/m/more", "/m"],
  ["/results", "/deliveries"],
  ["/results/x", "/deliveries"],
  ["/reports", "/deliveries"],
  ["/reports/new", "/deliveries"],
  ["/analysis", "/deliveries"],
  ["/analysis/new", "/deliveries"],
  ["/analysis/x", "/deliveries"],
  ["/reports/x", "/deliveries?report=x"],
  ["/reports/x/edit", "/deliveries?report=x"],
];

for (const [from, to] of REDIRECTS) {
  test(`old link ${from} lands on ${to}`, async ({ page }) => {
    await page.goto(from);
    const here = new URL(page.url());
    expect(`${here.pathname}${here.search}`).toBe(to);
  });
}
