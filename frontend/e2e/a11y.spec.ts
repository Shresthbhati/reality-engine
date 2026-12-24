import AxeBuilder from "@axe-core/playwright";
import { test, expect, type Page } from "@playwright/test";
import { API_URL, PRO_MODE, seed } from "./support";

// UI10: no serious or critical axe findings, and the Studio can be used without a mouse.
test.use({ storageState: PRO_MODE });
// software rendering, so no graphics driver is involved
test.use({ launchOptions: { args: ["--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] } });

const { worldId } = seed();
const WORLD = `/worlds/${worldId}`;

async function serious(page: Page): Promise<string[]> {
  const { violations } = await new AxeBuilder({ page }).analyze();
  return violations
    .filter((v) => v.impact === "serious" || v.impact === "critical")
    .map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`);
}

for (const [name, url, ready] of [
  ["Home", "/", "h1"],
  ["Capture", "/capture", "h1"],
  ["Studio", WORLD, '[data-testid="scene-tree"]'],
] as const) {
  test(`${name} has no serious or critical axe findings`, async ({ page }) => {
    await page.goto(url);
    await expect(page.locator(ready).first()).toBeVisible();
    expect(await serious(page)).toEqual([]);
  });
}

test("keyboard only: open a world, pick a wall, read its length, export a plan", async ({ page, request }) => {
  const wir = (await (await request.get(`${API_URL}/api/worlds/${worldId}/worldir`)).json()) as {
    entities: Record<string, { type: string; name?: string }>;
  };
  const wall = Object.keys(wir.entities).find((id) => wir.entities[id].type === "wall" || wir.entities[id].name?.toLowerCase().includes("wall"));
  expect(wall).toBeDefined();

  await page.goto(WORLD);
  const row = page.getByTestId(`scene-row-${wall}`).locator("button").filter({ hasText: /./ }).first();
  await row.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("dimension-rows").getByText(/Length|Width/i).first()).toBeVisible();

  const open = page.getByRole("button", { name: "Export", exact: true });
  await open.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Universal Exporter" });
  await expect(dialog.getByRole("button", { name: "Close export dialog" })).toBeFocused();
  const plan = dialog.getByRole("button", { name: /SVG Plan/ });
  for (let i = 0; i < 40 && !(await plan.evaluate((el) => el === document.activeElement)); i++) await page.keyboard.press("Tab");
  await expect(plan).toBeFocused();
  const download = page.waitForEvent("download");
  await page.keyboard.press("Enter");
  expect((await download).suggestedFilename()).toBe(`${worldId}.svg`);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(open).toBeFocused();
  await page.keyboard.press("Enter");
  await dialog.getByRole("button", { name: "Close export dialog" }).press("Enter");
  await expect(open).toBeFocused();
});
