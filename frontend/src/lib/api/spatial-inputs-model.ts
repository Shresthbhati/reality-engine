/** "Spatial inputs" presentation model (pure, no imports so `npm run test:contract` can run it). */

/** The fields of the server's ``spatial_inputs.v1`` payload that the Studio reads. */
export interface SpatialInputsSummaryDto {
  observations: { has_mask: boolean }[];
  cross_view_associations: unknown[];
  scale_state: { basis: string };
}

export function describeSpatialInputs(s: SpatialInputsSummaryDto): string {
  const masked = s.observations.filter((o) => o.has_mask).length;
  return `${s.observations.length} obs (${masked} masked), ${s.cross_view_associations.length} matches, scale ${s.scale_state.basis}`;
}
