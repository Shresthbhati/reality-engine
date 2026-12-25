import { test, expect } from "@playwright/test";
import { noHorizontalScroll, seed } from "./support";

for (const size of [
  { width: 1280, height: 800 },
  { width: 1024, height: 768 },
]) {
  for (const route of ["/", "/worlds", "/evidence"]) {
    test(`no horizontal scrollbar on ${route} at ${size.width}x${size.height}`, async ({ page }) => {
      await page.setViewportSize(size);
      await page.goto(route);
      await expect(page.locator("footer").getByRole("status")).toContainText(/Online|Offline/);
      await noHorizontalScroll(page);
    });
  }
}

test("viewport takes at least 60% of the window at 1440x900 (Studio four zones)", async ({ page }) => {
  const { worldId } = seed();
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/worlds/${worldId}`);
  await expect(page.locator("footer").getByRole("status")).toContainText(/Online|Offline/);
  const vp = page.locator("canvas").first();
  await expect(vp).toBeVisible();
  const box = await vp.boundingBox();
  expect(box).not.toBeNull();
  const share = (box!.width / 1440) * 100;
  expect(share).toBeGreaterThanOrEqual(60);
});
