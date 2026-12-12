import { test, expect } from "@playwright/test";
import { visit, noHorizontalScroll } from "./support";

const TABS = ["Home", "Capture", "Evidence", "Sessions", "More"];

for (const route of ["/m", "/m/camera", "/m/evidence", "/m/sessions", "/m/more"]) {
  test(`mobile ${route}: tab bar visible, no overflow, no errors`, async ({ page }) => {
    const bag = await visit(page, route);
    const tabs = page.getByRole("navigation", { name: "Primary" });
    for (const t of TABS) await expect(tabs.getByRole("link", { name: t })).toBeVisible();
    await noHorizontalScroll(page);
    expect(bag.errors).toEqual([]);
  });
}

test("camera page explains itself when getUserMedia is unavailable (not blank)", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "mediaDevices", { value: undefined, configurable: true });
  });
  await page.goto("/m/camera");
  const alert = page.getByRole("alert").filter({ hasText: /camera/i });
  await expect(alert).toBeVisible();
  await expect(alert.getByRole("button", { name: /Try camera again/i })).toBeVisible();
});

test("camera page shows live coverage hint when backend coverage is available", async ({ page }) => {
  const worldId = "wld_test_coverage_hint";
  await page.route(`**/api/worlds/${worldId}/capture-coverage`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        available: true,
        reason: null,
        walls: [
          {
            index: 1,
            label: "wall 1",
            between: ["A", "B"],
            p0: [-3, -3],
            p1: [3, -3],
            status: "weak",
            covered_fraction: 0.4,
            multi_view_fraction: 0.1,
            hint: "Take 2 more photos of wall 1, standing on opposite side.",
          },
        ],
        hints: ["Take 2 more photos of wall 1, standing on opposite side."],
        summary: { seen: 0, weak: 1, not_seen: 0 },
      }),
    });
  });

  await page.goto(`/m/camera?world=${worldId}`);
  const hint = page.getByTestId("live-coverage-hint");
  await expect(hint).toBeVisible();
  await expect(hint).toContainText("Take 2 more photos of wall 1, standing on opposite side.");
});

test("camera page recovers offline queued photos from IndexedDB across page reload", async ({ page }) => {
  await page.goto("/m/camera");
  // Seed pending item in IndexedDB before reload
  await page.evaluate(async () => {
    const req = indexedDB.open("reality-engine-offline-capture", 1);
    req.onupgradeneeded = (e: IDBVersionChangeEvent) => {
      const db = (e.target as IDBOpenDBRequest).result;
      if (!db.objectStoreNames.contains("capture-photos")) {
        db.createObjectStore("capture-photos", { keyPath: "id" });
      }
    };
    await new Promise<void>((resolve, reject) => {
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction("capture-photos", "readwrite");
        const store = tx.objectStore("capture-photos");
        const blob = new Blob(["fake photo data"], { type: "image/jpeg" });
        store.put({
          id: "photo-offline-test-1",
          name: "offline_test.jpg",
          size: 1024,
          type: "image/jpeg",
          blob,
          status: "queued",
          worldId: null,
          attempts: 0,
          createdAt: Date.now(),
        });
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      };
      req.onerror = () => reject(req.error);
    });
  });

  // Reload page - should hydrate offline item
  await page.reload();
  const queueList = page.getByRole("list");
  await expect(queueList).toBeVisible();
  await expect(queueList.getByText("offline_test.jpg")).toBeVisible();
});

test("/m/evidence covers empty, quality loading, success, failure+retry, and keyboard focus at phone width", async ({ page }) => {
  // 1. Empty state
  await page.route("**/api/evidence?*", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ items: [] }) }),
  );
  await page.route("**/api/evidence", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ items: [] }) }),
  );
  await page.route("**/api/evidence/quality", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [],
        counts: { total: 0, accepted: 0, accepted_with_warning: 0, needs_review: 0, rejected: 0, not_inspected: 0 },
        not_screened_non_photo: 0,
      }),
    }),
  );

  await page.goto("/m/evidence");
  await expect(page.getByText("No Evidence has been added yet.")).toBeVisible();

  // 2. Populated list + quality failure -> Retry recovery
  const evidenceItem = {
    id: "ev_mob_1",
    name: "kitchen_01.jpg",
    type: "photo",
    processingState: "PROCESSED",
    processingStateRaw: "PROCESSED",
    sessionId: "sess_1",
    sessionName: "Kitchen",
    location: "Kitchen",
    capturedAt: "2026-12-12T10:00:00Z",
  };
  let qualityFail = true;

  await page.route("**/api/evidence?*", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ items: [evidenceItem] }) }),
  );
  await page.route("**/api/evidence", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ items: [evidenceItem] }) }),
  );
  await page.route("**/api/evidence/quality", (route) => {
    if (qualityFail) {
      return route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Quality service down" }),
      });
    }
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [{ id: "ev_mob_1", result: "accepted", score: 92 }],
        counts: { total: 1, accepted: 1, accepted_with_warning: 0, needs_review: 0, rejected: 0, not_inspected: 0 },
        not_screened_non_photo: 0,
      }),
    });
  });

  await page.reload();
  await expect(page.getByText("kitchen_01.jpg")).toBeVisible();
  await expect(page.getByText(/Quality results are not available right now/i)).toBeVisible();

  // Click Retry -> quality chip appears from API
  qualityFail = false;
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByTestId("quality-chip")).toContainText("92");

  // 3. Keyboard accessibility & phone-width layout
  const itemLink = page.getByRole("link", { name: /kitchen_01\.jpg/i });
  await itemLink.focus();
  await expect(itemLink).toBeFocused();
  await noHorizontalScroll(page);
});
