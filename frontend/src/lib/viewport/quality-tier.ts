// VW06: Quality tier — soft corners + render quality presets.
//
// Three tiers: low / medium / high. The tier controls shadow map size,
// point-cloud decimation, and whether soft corners are used on bounds blocks.
// Never changes what is shown, only how it is rendered.

export type QualityTier = "low" | "medium" | "high";

export const QUALITY: Record<QualityTier, { shadowMap: number; pointDecimate: number; softCorners: boolean }> = {
  low: { shadowMap: 512, pointDecimate: 8, softCorners: false },
  medium: { shadowMap: 1024, pointDecimate: 4, softCorners: true },
  high: { shadowMap: 2048, pointDecimate: 2, softCorners: true },
};

export function qualityFor(tier: QualityTier | string): QualityTier {
  switch (tier) {
    case "low": return "low";
    case "high": return "high";
    default: return "medium";
  }
}

export function shadowMapSize(tier: QualityTier): number {
  return QUALITY[tier].shadowMap;
}

export function pointDecimate(tier: QualityTier): number {
  return QUALITY[tier].pointDecimate;
}

export function softCorners(tier: QualityTier): boolean {
  return QUALITY[tier].softCorners;
}
