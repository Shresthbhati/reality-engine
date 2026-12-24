/** Pure render-quality choice (no three.js): 2 = shadows + contact shading, 1 = shadows, 0 = neither. */

export type Tier = 0 | 1 | 2;

/** Slower than 30 fps drops a tier, faster than about 70 fps regains one, anything between stays. */
export function nextTier(current: Tier, medianFrameMs: number): Tier {
  if (medianFrameMs > 33) return Math.max(0, current - 1) as Tier;
  if (medianFrameMs < 14) return Math.min(2, current + 1) as Tier;
  return current;
}
