import { test, expect } from "@playwright/test";

// 1x1 PNG pixel for deterministic browser image decoding in route-intercepted tests.
const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);

const WORLDS_PAYLOAD = {
  items: [
    {
      id: "world-thumb-ok",
      name: "Thumb Loaded World",
      description: null,
      status: "active",
      latitude: null,
      longitude: null,
      current_version_id: "v1",
      session_count: 1,
      created_at: "2026-12-01T10:00:00Z",
      thumbnail_url: "/api/worlds/world-thumb-ok/thumbnail?v=v1",
    },
    {
      id: "world-thumb-fail",
      name: "Thumb Broken World",
      description: null,
      status: "active",
      latitude: null,
      longitude: null,
      current_version_id: "v1",
      session_count: 1,
      created_at: "2026-12-01T09:00:00Z",
      thumbnail_url: "/api/worlds/world-thumb-fail/thumbnail?v=v1",
    },
    {
      id: "world-thumb-none",
      name: "Thumb Empty World",
      description: null,
      status: "active",
      latitude: null,
      longitude: null,
      current_version_id: null,
      session_count: 0,
      created_at: "2026-12-01T08:00:00Z",
      thumbnail_url: null,
    },
  ],
};

test("HomeDashboard and WorldCard render thumbnails, fall back on 404, and stay responsive", async ({ page }) => {
  await page.route("**/api/worlds**", async (route) => {
    const url = route.request().url();
    if (url.includes("/thumbnail")) {
      if (url.includes("world-thumb-ok")) {
        return route.fulfill({ status: 200, contentType: "image/png", body: TINY_PNG });
      }
      return route.fulfill({ status: 404, contentType: "application/json", body: '{"detail":"Not found"}' });
    }
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(WORLDS_PAYLOAD) });
  });

  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/");

  const recent = page.getByRole("region", { name: "Recent Worlds" });
  const okLink = recent.getByRole("link", { name: /Thumb Loaded World/ });
  const failLink = recent.getByRole("link", { name: /Thumb Broken World/ });
  const noneLink = recent.getByRole("link", { name: /Thumb Empty World/ });

  await expect(okLink).toBeVisible();
  const okImg = okLink.locator("img");
  await expect(okImg).toHaveAttribute("alt", "");
  await expect.poll(() => okImg.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth > 0)).toBe(true);

  await expect(failLink.locator("img")).toHaveCount(0);
  await expect(failLink.locator("svg[aria-hidden='true']")).toHaveCount(1);
  await expect(noneLink.locator("img")).toHaveCount(0);

  const homeOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(homeOverflow).toBeLessThanOrEqual(0);

  await page.goto("/worlds");
  const okCard = page.locator('[data-testid="world-card"][data-world-id="world-thumb-ok"]');
  const failCard = page.locator('[data-testid="world-card"][data-world-id="world-thumb-fail"]');

  await expect(okCard.getByRole("link", { name: "Open Thumb Loaded World" })).toBeVisible();
  const cardImg = okCard.locator("img");
  await expect.poll(() => cardImg.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth > 0)).toBe(true);

  await expect(failCard.locator("img")).toHaveCount(0);
  await expect(failCard.locator("svg[aria-hidden='true']").first()).toBeVisible();

  const worldsOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(worldsOverflow).toBeLessThanOrEqual(0);
});
