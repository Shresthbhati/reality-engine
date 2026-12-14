import { spawnSync } from "node:child_process";

const env = {
  ...process.env,
  REAL_UPLOAD_STRESS: "1",
};

const result = spawnSync(
  process.platform === "win32" ? "npx.cmd" : "npx",
  ["playwright", "test", "e2e/capture-upload-stress.spec.ts", "--project=desktop", "--workers=1", ...process.argv.slice(2)],
  { stdio: "inherit", env, shell: process.platform === "win32" },
);

process.exit(result.status ?? 1);
