/**
 * VW07: the five view styles, judged on pixels (never on a stored picture: graphics cards differ).
 * Renders in software, so no graphics driver is involved:
 *   cd frontend && npx playwright test viewer-looks --project=desktop --workers=1
 */
import { test, expect, type Locator, type Page } from "@playwright/test";
import { seed, visit } from "./support";

test.use({ launchOptions: { args: ["--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] } });

const STYLES = ["realistic", "clay", "xray", "wireframe", "confidence"] as const;

/** The middle half of the canvas (panels float over its edges), once two shots a second apart are identical. */
async function settledShot(page: Page, canvas: Locator, path: string): Promise<Buffer> {
  const box = await canvas.boundingBox();
  if (!box) throw new Error("the canvas has no size");
  const clip = { x: box.x + box.width / 4, y: box.y + box.height / 4, width: box.width / 2, height: box.height / 2 };
  let shot = await page.screenshot({ clip });
  await expect(async () => {
    await page.waitForTimeout(1000);
    const next = await page.screenshot({ clip });
    const same = next.equals(shot);
    shot = next;
    expect(same, "the picture is still changing").toBe(true);
  }).toPass({ timeout: 90_000 });
  await canvas.screenshot({ path });
  return shot;
}

/** Decodes PNGs in the page (no image library needed) and measures them. */
async function measure(page: Page, a: Buffer, b?: Buffer) {
  return page.evaluate(async ([first, second]) => {
    const pixels = async (base64: string) => {
      const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
      const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
      const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
      context.drawImage(image, 0, 0);
      return context.getImageData(0, 0, image.width, image.height).data;
    };
    const one = await pixels(first as string);
    const two = second ? await pixels(second) : null;
    const counts = new Map<number, number>();
    for (let i = 0; i < one.length; i += 4) {
      const key = (one[i] << 16) | (one[i + 1] << 8) | one[i + 2];
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    // saturation is judged on what is drawn: a dark tinted backdrop would otherwise count as strongly coloured
    const backdrop = [...counts.entries()].sort((x, y) => y[1] - x[1])[0][0];
    let saturation = 0, drawn = 0, differing = 0;
    for (let i = 0; i < one.length; i += 4) {
      const [r, g, bl] = [one[i], one[i + 1], one[i + 2]];
      if (two && Math.max(Math.abs(r - two[i]), Math.abs(g - two[i + 1]), Math.abs(bl - two[i + 2])) > 16) differing++;
      if (((r << 16) | (g << 8) | bl) === backdrop) continue;
      const max = Math.max(r, g, bl);
      saturation += max ? (max - Math.min(r, g, bl)) / max : 0;
      drawn++;
    }
    const total = one.length / 4;
    return { colours: counts.size, drawn: drawn / total, saturation: drawn ? saturation / drawn : 0, differing: differing / total };
  }, [a.toString("base64"), b?.toString("base64") ?? null] as const);
}

test("the five view styles look like what they claim", async ({ page }, testInfo) => {
  test.setTimeout(600_000); // software rendering is slow
  const bag = await visit(page, `/worlds/${seed().worldId}`);
  const canvas = page.locator("canvas").first();
  await expect(canvas).toBeVisible();

  const shots = {} as Record<(typeof STYLES)[number], Buffer>;
  for (const style of STYLES) {
    const button = page.getByTestId(`render-mode-${style}`);
    await expect(button).toBeEnabled({ timeout: 60_000 });
    await button.click();
    await expect(button).toHaveAttribute("aria-pressed", "true");
    shots[style] = await settledShot(page, canvas, testInfo.outputPath(`${style}.png`));
    expect((await measure(page, shots[style])).colours, `${style} is one flat colour`).toBeGreaterThan(1);
  }

  expect((await measure(page, shots.realistic, shots.confidence)).differing, "Real and Evidence look alike").toBeGreaterThan(0.05);
  const clay = await measure(page, shots.clay);
  expect(clay.drawn, "Clay drew nothing to judge").toBeGreaterThan(0.01);
  expect(clay.saturation, "Clay is coloured").toBeLessThan(0.1);
  expect(bag.errors).toEqual([]);
});
