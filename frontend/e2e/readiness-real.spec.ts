import fs from "node:fs";
import path from "node:path";
import { test, expect, type APIRequestContext } from "@playwright/test";
import { API_URL } from "./support";

async function createWorld(request: APIRequestContext, name: string): Promise<string> {
  const res = await request.post(`${API_URL}/api/worlds`, { data: { name } });
  expect(res.ok(), `POST /api/worlds -> ${res.status()}`).toBeTruthy();
  return ((await res.json()) as { id: string }).id;
}

const root = path.resolve(__dirname, "..", "..");
const IMAGES = path.join(root, "datasets", "south_building", "images");
const SIX = fs.existsSync(IMAGES)
  ? fs.readdirSync(IMAGES).filter((f) => /\.jpg$/i.test(f)).sort().slice(15, 21).map((f) => path.join(IMAGES, f))
  : [];

test("[real-backend] Studio readiness panel reads live system endpoints without fabricating hardware metrics", async ({
  page,
  request,
}) => {
  const worldId = await createWorld(request, "Real Readiness Probe");
  await page.goto(`/worlds/${worldId}`);

  await page.getByTestId("toggle-readiness-panel").click();
  const panel = page.getByTestId("readiness-panel");
  await expect(panel).toBeVisible();

  await expect(page.getByTestId("readiness-ram-value")).toContainText("Not reported by backend");
  await expect(page.getByTestId("readiness-disk-value")).toContainText("Not reported by backend");
  await expect(page.getByTestId("readiness-tools")).toContainText("COLMAP");
  await expect(page.getByTestId("readiness-runtime")).toContainText("colmap");
  await expect(page.getByTestId("readiness-workers")).toContainText("Live workers");

  // Recheck button performs a live refresh
  await page.getByTestId("readiness-refresh").click();
  await expect(page.getByTestId("readiness-timestamp")).toBeVisible();
});

test("[real-backend] terminal admission refusal stops UI polling and displays backend refusal", async ({
  page,
  request,
}) => {
  test.setTimeout(5 * 60_000);
  if (SIX.length < 6) {
    test.skip(true, `South Building fixture missing at ${IMAGES}`);
    return;
  }

  // Upload 6 real photos to create a reconstruction job.
  const form = new FormData();
  form.append("name", "Real Admission Refusal E2E");
  for (const filePath of SIX) {
    form.append("files", new Blob([fs.readFileSync(filePath)], { type: "image/jpeg" }), path.basename(filePath));
  }
  const formRes = await fetch(`${API_URL}/api/reconstructions`, { method: "POST", body: form });
  expect(formRes.ok, `POST /api/reconstructions -> ${formRes.status}`).toBeTruthy();
  const { world_id: worldId } = (await formRes.json()) as { world_id: string };

  let statusPollCount = 0;
  page.on("request", (req) => {
    if (req.url().includes(`/api/worlds/${worldId}/status`)) {
      statusPollCount += 1;
    }
  });

  await page.goto(`/worlds/${worldId}`);

  // Wait for job to settle (either terminal FAILED/admission refusal or model built).
  let settledState = "";
  let failureMessage = "";
  await expect
    .poll(
      async () => {
        const stRes = await request.get(`${API_URL}/api/worlds/${worldId}/status`);
        const st = (await stRes.json()) as {
          state: string;
          in_progress: boolean;
          job?: { status?: string; stage?: string | null } | null;
          failure?: { message?: string } | null;
        };
        if (!st.in_progress && (st.state === "FAILED" || st.state === "CANCELLED" || st.state === "READY_TO_INSPECT" || st.state === "PARTIALLY_COMPLETE")) {
          settledState = st.state;
          failureMessage = st.failure?.message ?? "";
          return "settled";
        }
        return `${st.state}:${st.job?.status ?? "none"}:${st.job?.stage ?? "none"}`;
      },
      { timeout: 4 * 60_000, intervals: [2000, 3000] },
    )
    .toBe("settled");

  if (settledState !== "FAILED") {
    test.skip(true, `Host had sufficient resources; job settled as ${settledState} instead of admission refusal`);
    return;
  }

  // Wait briefly for the browser's active poll to observe the terminal state, then record count.
  await expect(page.getByTestId("reconstruction-state").first()).toHaveText(/Resource refused|Failed/i, { timeout: 15_000 });
  if (/admission\s+refused/i.test(failureMessage)) {
    await expect(page.getByTestId("reconstruction-state").first()).toHaveText(/Resource refused/i);
    await expect(page.getByTestId("retry-reconstruction")).toHaveCount(0);
    await expect(page.getByTestId("failure-raw-diagnostic")).toContainText("admission refused");
  }

  const pollsAtTerminal = statusPollCount;
  await page.waitForTimeout(9500);
  expect(statusPollCount).toBe(pollsAtTerminal);
});
