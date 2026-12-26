import { test } from "node:test";
import assert from "node:assert/strict";
import { isSoftwareRenderer } from "../../src/lib/viewport/quality-tier.ts";

test("CPU rasterisers are recognised and real GPUs are not", () => {
  for (const n of ["ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device), SwiftShader driver)", "llvmpipe (LLVM 15.0.7, 256 bits)", "Microsoft Basic Render Driver"]) assert.equal(isSoftwareRenderer(n), true, n);
  for (const n of ["ANGLE (NVIDIA, NVIDIA GeForce RTX 4050 Laptop GPU Direct3D11)", "Apple M2", "Mali-G78"]) assert.equal(isSoftwareRenderer(n), false, n);
});
