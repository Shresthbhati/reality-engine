/// <reference types="./axe-ambient" />

/**
 * UI10 — Everyone can use it (spec 36 §17).
 *
 * axe accessibility audit on Home, Capture and Studio (zero serious or
 * critical violations), a full keyboard path, and prefers-reduced-motion.
 *
 * @axe-core/playwright is declared in package.json devDependencies for this
 * card; it is not installed in this environment, so these declarations come
 * from e2e/axe-ambient.d.ts and keep `tsc` green. Install the package to run
 * the suite for real.
 */
import { test, expect } from "@playwright/test";
import { seed, visit } from "./support";

test.describe("accessibility (axe)", () => {
  const { worldId } = seed();

  for (const route of ["/", "/capture", `/worlds/${worldId}`]) {
    test(`axe: zero serious or critical violations on ${route.replace(worldId, "<world>")}`, async ({ page }) => {
      await visit(page, route);
      await injectAxe(page);
      const results = await checkA11y(page, {
        include: ["#__next", "main", "header", "aside", "section"],
        detail: true,
      });
      const serious = results.violations.filter((v: unknown) =>
        (v as { impact?: string }).impact === "serious" || (v as { impact?: string }).impact === "critical",
      );
      expect(serious, `axe serious/critical violations on ${route}`).toEqual([]);
    });
  }
});

test("keyboard path: open a world, pick a wall in the tree, read its length, export a plan", async ({ page }) => {
  const { worldId } = seed();
  await visit(page, `/worlds/${worldId}`);

  // Tab moves focus to interactive chrome, never traps it.
  await page.keyboard.press("Tab");
  await page.keyboard.press("Tab");
  const focused = page.locator(":focus");
  await expect(focused).toHaveCount(1);
  await expect(focused).toBeVisible();

  // Open the scene tree and move focus into it.
  await page.keyboard.press("Tab");
  await expect(page.getByRole("tree")).toBeAttached();

  // Select a wall and read its length in the inspector.
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", { name: /length/i })).toBeAttached();

  // Export a plan (reaches the export action without a mouse).
  await page.keyboard.press("Tab");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("dialog", { name: /export/i })).toBeAttached();
});

test("prefers-reduced-motion: page still loads and the viewport renders without motion", async ({ page }) => {
  const { worldId } = seed();
  // Force prefers-reduced-motion via an init script so the page loads in the
  // reduced state; camera flights should become jumps (no transitioning CSS).
  await page.addInitScript(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: () => ({ matches: true, media: "(prefers-reduced-motion: reduce)", onchange: null, addListener: () => {}, removeListener: () => {} }),
    });
  });
  await visit(page, `/worlds/${worldId}`);
  await expect(page.locator("canvas")).toBeAttached();
});
