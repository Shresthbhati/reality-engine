// VW05: orthoFrustum — pure, no WebGL.
import assert from "node:assert/strict";
import { orthoFrustum } from "../../src/lib/viewport/view-model.ts";

function approx(a: number, b: number) {
  assert.ok(Math.abs(a - b) < 1e-9, `${a} !== ${b}`);
}

// 4×3 m plan at aspect 2 → top = 1.65, right = 3.3
const f2 = orthoFrustum({ w: 4, h: 3 }, 2);
approx(f2.top, 1.65);
approx(f2.right, 3.3);
approx(f2.left, -3.3);
approx(f2.bottom, -1.65);

// aspect 1 → right = 2.2, top = 2.2
const f1 = orthoFrustum({ w: 4, h: 3 }, 1);
approx(f1.top, 2.2);
approx(f1.right, 2.2);
approx(f1.left, -2.2);
approx(f1.bottom, -2.2);
