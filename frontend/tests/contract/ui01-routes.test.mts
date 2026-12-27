/**
 * Contract test for UI01 — Old links go to the right place (BUILD_SPEC UI01, 36_UI_SPEC §2).
 *
 * Verifies:
 * 1. `next.config.ts` keeps `turbopack`, `output`, and `outputFileTracingRoot` and emits temporary (permanent: false) redirects.
 * 2. Every redirect destination exists as an App Router page and does not loop into another redirect.
 * 3. `e2e/routes.spec.ts` REDIRECTS table matches `next.config.ts` OLD_ROUTE_REDIRECTS.
 * 4. Every static internal `<Link href="...">`, `href: "..."`, `router.push/replace/prefetch(...)`, and `redirect(...)`
 *    under `src/` (excluding `src/app/api/`) resolves to an existing App Router page or configured redirect.
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = path.resolve(HERE, "..", "..");
const APP_DIR = path.join(FRONTEND_DIR, "src", "app");
const SRC_DIR = path.join(FRONTEND_DIR, "src");

function collectAppRoutes(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "api") continue;
      collectAppRoutes(full, out);
    } else if (entry.name === "page.tsx" || entry.name === "page.ts") {
      const rel = path.relative(APP_DIR, dir).replace(/\\/g, "/");
      const segments = rel
        .split("/")
        .filter((s) => s && !(s.startsWith("(") && s.endsWith(")")));
      out.push("/" + segments.join("/"));
    }
  }
  return out.sort();
}

function collectSourceFiles(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (full === path.join(APP_DIR, "api")) continue;
      collectSourceFiles(full, out);
    } else if (/\.(ts|tsx|js|jsx|mjs|mts)$/.test(entry.name)) {
      out.push(full);
    }
  }
  return out;
}

function patternToRegex(pattern: string): RegExp {
  const escaped = pattern
    .replace(/[.+?^${}()|[\]\\]/g, "\\$&")
    .replace(/\\\[([^\]]+)\\\]/g, "[^/]+")
    .replace(/:([A-Za-z0-9_]+)/g, "[^/]+");
  return new RegExp(`^${escaped}/?$`);
}

function parseConfiguredRedirects(): {
  sourceText: string;
  redirects: Array<{ source: string; destination: string; permanent: boolean }>;
} {
  const sourceText = fs.readFileSync(path.join(FRONTEND_DIR, "next.config.ts"), "utf8");
  const redirects: Array<{ source: string; destination: string; permanent: boolean }> = [];
  const blockMatch = /const OLD_ROUTE_REDIRECTS\s*=\s*\[([\s\S]*?)\]\.map\(\(r\)\s*=>\s*\(\{\s*\.\.\.r,\s*permanent:\s*(false|true)\s*\}\)\);/.exec(
    sourceText,
  );
  assert.ok(blockMatch, "next.config.ts must define OLD_ROUTE_REDIRECTS with .map((r) => ({ ...r, permanent: false }))");
  const permanent = blockMatch[2] === "true";
  const rowRe = /\{\s*source:\s*"([^"]+)",\s*destination:\s*"([^"]+)"\s*\}/g;
  let m: RegExpExecArray | null;
  while ((m = rowRe.exec(blockMatch[1])) !== null) {
    redirects.push({ source: m[1], destination: m[2], permanent });
  }
  return { sourceText, redirects };
}

function parseE2eRedirects(): Array<[string, string]> {
  const text = fs.readFileSync(path.join(FRONTEND_DIR, "e2e", "routes.spec.ts"), "utf8");
  const blockMatch = /const REDIRECTS:\s*Array<\[string,\s*string\]>\s*=\s*\[([\s\S]*?)\];/.exec(text);
  assert.ok(blockMatch, "e2e/routes.spec.ts must define REDIRECTS");
  const rows: Array<[string, string]> = [];
  const rowRe = /\[\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\]/g;
  let m: RegExpExecArray | null;
  while ((m = rowRe.exec(blockMatch[1])) !== null) {
    rows.push([m[1], m[2]]);
  }
  return rows;
}

const APP_ROUTES = collectAppRoutes(APP_DIR);
const { sourceText: NEXT_CONFIG_TEXT, redirects: CONFIG_REDIRECTS } = parseConfiguredRedirects();

test("next.config.ts preserves turbopack, output, and outputFileTracingRoot and uses temporary redirects", () => {
  assert.ok(NEXT_CONFIG_TEXT.includes("turbopack:"), "turbopack config must be preserved");
  assert.ok(NEXT_CONFIG_TEXT.includes('output: "standalone"'), "standalone output config must be preserved");
  assert.ok(NEXT_CONFIG_TEXT.includes("outputFileTracingRoot:"), "outputFileTracingRoot must be preserved");
  assert.ok(NEXT_CONFIG_TEXT.includes("async redirects()"), "next.config.ts must export async redirects()");
  assert.ok(CONFIG_REDIRECTS.length > 0, "OLD_ROUTE_REDIRECTS must not be empty");
  for (const r of CONFIG_REDIRECTS) {
    assert.equal(r.permanent, false, `redirect ${r.source} -> ${r.destination} must be permanent: false`);
  }
});

test("every UI01 redirect points to an existing App Router page without looping", () => {
  for (const r of CONFIG_REDIRECTS) {
    const destPath = r.destination.split("?")[0].split("#")[0];
    const targetExists = APP_ROUTES.some((route) => patternToRegex(route).test(destPath));
    assert.ok(targetExists, `redirect target does not exist: ${r.source} -> ${r.destination}`);

    const loops = CONFIG_REDIRECTS.some((other) => patternToRegex(other.source).test(destPath));
    assert.equal(loops, false, `redirect target loops back into another redirect: ${r.source} -> ${r.destination}`);
  }
});

test("e2e/routes.spec.ts REDIRECTS matches next.config.ts OLD_ROUTE_REDIRECTS", () => {
  const e2eRows = parseE2eRedirects();
  assert.equal(e2eRows.length, CONFIG_REDIRECTS.length, "redirect count mismatch between routes.spec.ts and next.config.ts");
  for (const [from, to] of e2eRows) {
    const matched = CONFIG_REDIRECTS.some((r) => {
      if (!patternToRegex(r.source).test(from)) return false;
      const expected = r.destination.replace(/:id/g, "x");
      return r.destination === to || expected === to;
    });
    assert.ok(matched, `e2e redirect [${from}, ${to}] has no matching rule in next.config.ts`);
  }
});

test("UI01 deferred legacy page files are preserved (not deleted)", () => {
  const preserved = [
    "/team",
    "/sites",
    "/sessions/[id]/map",
    "/worlds/[id]/adoptions",
    "/worlds/[id]/proposals",
    "/worlds/[id]/pipeline",
  ];
  for (const route of preserved) {
    assert.ok(APP_ROUTES.includes(route), `deferred route page file missing: ${route}`);
  }
});

test("every static internal link and router target in src/ resolves to a page or configured redirect", () => {
  const files = collectSourceFiles(SRC_DIR);
  const patterns = [
    /href\s*=\s*["'](\/[^"']*)["']/g,
    /href\s*=\s*\{\s*["'](\/[^"']*)["']\s*\}/g,
    /\bhref\s*:\s*["'](\/[^"']*)["']/g,
    /router\.(?:push|replace|prefetch)\(\s*["'](\/[^"']*)["']/g,
    /\bredirect\(\s*["'](\/[^"']*)["']/g,
  ];
  const broken: string[] = [];
  for (const file of files) {
    const rel = path.relative(FRONTEND_DIR, file).replace(/\\/g, "/");
    const lines = fs.readFileSync(file, "utf8").split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      for (const re of patterns) {
        re.lastIndex = 0;
        let m: RegExpExecArray | null;
        while ((m = re.exec(lines[i])) !== null) {
          const raw = m[1];
          if (raw.startsWith("/api/") || raw.startsWith("//")) continue;
          const pathname = raw.split("#")[0].split("?")[0];
          const okPage = APP_ROUTES.some((route) => patternToRegex(route).test(pathname));
          const okRedir = CONFIG_REDIRECTS.some((r) => patternToRegex(r.source).test(pathname));
          if (!okPage && !okRedir) {
            broken.push(`${rel}:${i + 1} -> ${raw}`);
          }
        }
      }
    }
  }
  assert.deepEqual(broken, [], `broken static internal links found:\n${broken.join("\n")}`);
});
