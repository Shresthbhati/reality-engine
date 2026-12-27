import assert from "node:assert/strict";
import { test } from "node:test";

import { cropUrl } from "../../src/lib/inspector/parts-attributes-model.ts";

test("the crop URL carries only ids, escaped", () => {
  assert.equal(cropUrl("wld_1", "evd_a#0", "ver_1"), "/api/worlds/wld_1/observation-crop?obs_id=evd_a%230&version=ver_1");
  assert.equal(cropUrl("wld_1", "evd_a#0"), "/api/worlds/wld_1/observation-crop?obs_id=evd_a%230");
});
