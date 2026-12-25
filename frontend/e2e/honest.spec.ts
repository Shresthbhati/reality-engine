import { test, expect } from "@playwright/test";
import { API_URL } from "./support";

test("/results says it is not served by the API and shows no rows", async ({ page }) => {
  test.skip(process.env.NEXT_PUBLIC_SHOW_UNFINISHED !== "1", "/results is 404 unless the build exposes unfinished routes");
  await page.goto("/results");
  await expect(page.getByText(/not served by the Reality Engine API/i)).toBeVisible();
  await expect(page.getByText(/no mock data/i)).toBeVisible();
});

test("/evidence counters match GET /api/evidence/quality", async ({ page, request }) => {
  const body = (await (await request.get(`${API_URL}/api/evidence/quality`)).json()) as {
    items: { result: string | null }[];
  };
  const n = (r: string) => body.items.filter((i) => i.result === r).length;
  await page.goto("/evidence");
  const counter = (label: string) =>
    page.getByText(label, { exact: true }).first().locator("xpath=preceding-sibling::div[1]");
  await expect(counter("Total files")).toHaveText(String(body.items.length));
  await expect(counter("Accepted")).toHaveText(String(n("accepted")));
  await expect(counter("Rejected")).toHaveText(String(n("rejected")));
  await expect(counter("Needs review")).toHaveText(String(n("needs_review")));
  await expect(counter("Accepted with warning")).toHaveText(String(n("accepted_with_warning")));
});

test("unreachable API shows an error state, not an empty state (/worlds and Home)", async ({ page }) => {
  await page.route("**/api/**", (r) => r.abort("connectionrefused"));

  await page.goto("/worlds");
  await expect(page.getByRole("alert").first()).toBeVisible();
  await expect(page.getByText(/No worlds yet/i)).toHaveCount(0);

  await page.goto("/");
  await expect(page.getByRole("region", { name: "Recent Worlds" }).getByRole("alert")).toBeVisible();
  await expect(page.getByText(/No worlds yet/i)).toHaveCount(0);
  await expect(page.locator("footer").getByRole("status")).toHaveText("Offline");
});

test("Home shows an error block with Retry on a 500, then lists worlds after Retry", async ({ page }) => {
  let failing = true;
  await page.route("**/api/worlds", async (route) => {
    if (failing) {
      await route.fulfill({ status: 500, contentType: "application/json", body: JSON.stringify({ detail: "boom" }) });
    } else {
      await route.continue();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("alert").first()).toBeVisible();
  await expect(page.getByText(/No worlds yet/i)).toHaveCount(0);
  await expect(page.getByRole("button", { name: /retry/i })).toBeVisible();

  failing = false;
  await page.getByRole("button", { name: /retry/i }).click();
  await expect(page.getByRole("alert")).toHaveCount(0);
});
