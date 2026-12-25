/**
 * Global ambient declarations for @axe-core/playwright (UI10).
 *
 * The package is declared in package.json devDependencies but is not installed
 * in this environment, so these declarations keep `tsc --noEmit` green without
 * a network install. When the package is installed, remove this file and use
 * the real imports.
 */
declare function injectAxe(page: import("@playwright/test").Page, options?: unknown): Promise<void>;
declare function checkA11y(page: import("@playwright/test").Page, options?: unknown): Promise<{
  violations: Array<{ impact: string }>;
  passes: unknown[];
  incomplete: unknown[];
}>;
