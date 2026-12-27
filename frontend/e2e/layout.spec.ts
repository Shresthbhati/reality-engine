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

test("studio: at 1100px every view mode is reachable and the legend leaves the toolbar free", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 800 });
  await page.goto(`/worlds/${seed().worldId}`);
  const group = page.getByTestId("render-mode-group");
  await expect(group).toBeVisible();
  const wrap = (await group.locator("..").boundingBox())!;
  for (const button of await group.getByRole("button").all()) {
    const box = (await button.boundingBox())!;
    expect(box.x).toBeGreaterThanOrEqual(wrap.x);
    expect(box.x + box.width).toBeLessThanOrEqual(wrap.x + wrap.width);
  }
  const legend = await page.getByTestId("render-mode-legend").boundingBox();
  const select = (await page.locator("select").filter({ hasText: "Orthographic" }).boundingBox())!;
  if (legend) expect(legend.y + legend.height).toBeLessThanOrEqual(select.y);
});
