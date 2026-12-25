import SpatialWorkstation from "@/components/workspace/SpatialWorkstation";

/**
 * A world. One Studio for everyone (decision 2026-11-07): the workstation, with world navigation, adaptive
 * inspector and contextual timeline. The former Simple "place viewer" and the Pro-mode switch were removed.
 */
export default async function WorldWorkspacePage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ entity?: string | string[] }>;
}) {
  const { id } = await params;
  const { entity } = await searchParams;
  const initialEntityId = Array.isArray(entity) ? entity[0] : (entity ?? null);
  return <SpatialWorkstation worldId={id} initialEntityId={initialEntityId} />;
}
