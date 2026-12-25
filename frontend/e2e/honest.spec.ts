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

test("HTTP 500 on Home worlds shows role=alert with Retry and recovers when API returns 200", async ({ page }) => {
  let fail = true;
  await page.route("**/api/worlds*", (route) => {
    if (fail) {
      return route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Injected server error" }),
      });
    }
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [
          {
            id: "w-ui07",
            name: "Recovered World",
            description: null,
            status: "active",
            latitude: null,
            longitude: null,
            session_count: 1,
            current_version_id: null,
            thumbnail_url: null,
            created_at: "2026-12-23T12:00:00Z",
          },
        ],
        total: 1,
      }),
    });
  });

  await page.goto("/");
  const recent = page.getByRole("region", { name: "Recent Worlds" });
  const alert = recent.getByRole("alert");
  await expect(alert).toBeVisible();
  await expect(alert).toContainText(/Couldn't load worlds\./);
  await expect(recent.getByText(/No worlds yet/i)).toHaveCount(0);

  const retryButton = alert.getByRole("button", { name: "Retry" });
  await expect(retryButton).toBeVisible();

  fail = false;
  await retryButton.click();
  await expect(recent.getByText("Recovered World")).toBeVisible();
  await expect(recent.getByRole("alert")).toHaveCount(0);
});
