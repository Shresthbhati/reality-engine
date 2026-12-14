import { spawnSync } from "node:child_process";

const args = process.argv.slice(2);
const realistic = args.includes("--realistic");
const extraArgs = args.filter((a) => a !== "--realistic");

const env = {
  ...process.env,
  REAL_UPLOAD_STRESS: "1",
  ...(realistic ? { UPLOAD_STRESS_PROFILE: "realistic" } : {}),
};

const result = spawnSync(
  process.platform === "win32" ? "npx.cmd" : "npx",
  ["playwright", "test", "e2e/capture-upload-stress.spec.ts", "--project=desktop", "--workers=1", ...extraArgs],
  { stdio: "inherit", env, shell: process.platform === "win32" },
);

process.exit(result.status ?? 1);
