/** Pure render-quality choice (no three.js): 2 = shadows + contact shading, 1 = shadows, 0 = neither. */

export type Tier = 0 | 1 | 2;

/** A CPU rasteriser (no usable GPU): every effect costs seconds there, so the viewport starts and stays light. */
export function isSoftwareRenderer(name: string): boolean {
  return /swiftshader|llvmpipe|softpipe|software|basic render/i.test(name);
}

/** Slower than 30 fps drops a tier, faster than about 70 fps regains one, anything between stays. */
export function nextTier(current: Tier, medianFrameMs: number): Tier {
  if (medianFrameMs > 33) return Math.max(0, current - 1) as Tier;
  if (medianFrameMs < 14) return Math.min(2, current + 1) as Tier;
  return current;
}

/**
 * A tier is dropped at once but won back only after three fast measurements in a row, so one slow moment does not
 * stick and alternating ones do not flip it.
 */
export function settleTier(state: { tier: Tier; fast: number }, medianRenderMs: number): { tier: Tier; fast: number } {
  const tier = nextTier(state.tier, medianRenderMs);
  if (tier <= state.tier) return { tier, fast: 0 };
  return state.fast < 2 ? { tier: state.tier, fast: state.fast + 1 } : { tier, fast: 0 };
}
