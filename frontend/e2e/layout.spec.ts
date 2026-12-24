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

test("studio: the viewport dominates, one analyze drawer, Escape returns focus", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/worlds/${seed().worldId}`);
  await expect(page.locator("canvas").first()).toBeVisible();

  const share = async () => {
    const box = await page.getByRole("main").filter({ has: page.locator("canvas") }).last().boundingBox();
    return (box!.width * box!.height) / (1440 * 900);
  };
  // Both side panels open leave about half the window (280 + 340 + 48): recorded, not asserted.
  const both = await share();
  test.info().annotations.push({ type: "viewport share, both panels open", description: both.toFixed(3) });
  console.log(`viewport share with both panels open: ${both.toFixed(3)}`);
  await page.keyboard.press("]");
  await expect.poll(share).toBeGreaterThanOrEqual(0.6);

  await page.getByRole("button", { name: /Bill of Quantities/ }).click();
  const checks = page.getByRole("button", { name: /Automated Issue & Clash Detection/ });
  await checks.click();
  await expect(page.getByTestId("analyze-drawer")).toHaveCount(1);
  await expect(page.getByTestId("analyze-drawer")).toHaveAccessibleName("Checks");

  await page.keyboard.press("Escape");
  await expect(page.getByTestId("analyze-drawer")).toHaveCount(0);
  await expect(checks).toBeFocused();
});
