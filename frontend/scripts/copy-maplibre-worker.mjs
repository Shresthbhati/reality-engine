// MapLibre 6 starts its worker from a URL next to its own module; a bundler moves the module and leaves the worker
// behind, so the map draws nothing. Serve the worker (and the chunk it imports) from public/ instead.
import { copyFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";

const from = new URL("../node_modules/maplibre-gl/dist/", import.meta.url);
const to = new URL("../public/maplibre/", import.meta.url);
mkdirSync(fileURLToPath(to), { recursive: true });
for (const name of ["maplibre-gl-worker.mjs", "maplibre-gl-shared.mjs"]) copyFileSync(new URL(name, from), new URL(name, to));
