"use client";

import { Fragment, useId, useState } from "react";
import { useRouter } from "next/navigation";
import { useApi } from "@/lib/api/hooks";
import { getWorldPlace } from "@/lib/api/places";
import { getSite, listSites } from "@/lib/api/sites";
import { adminPath, physicalPath, type PlaceLevel } from "@/lib/places/place-path-model";
import type { WorldIR } from "@/types/worldir";

/** One row, smallest area first. Each level opens its card as a native popover (Escape and outside click close it). */
function Row({ label, levels }: { label: string; levels: PlaceLevel[] }) {
  const id = useId();
  if (levels.length === 0) return null;
  return (
    <div role="group" aria-label={label} className="flex items-center gap-1 whitespace-nowrap">
      {levels.map((level, i) => (
        <Fragment key={level.key}>
          {i > 0 && <span aria-hidden="true" className="text-[var(--text-tertiary)]">›</span>}
          <button
            type="button"
            popoverTarget={`${id}${level.key}`}
            title={level.reason}
            className={`shrink-0 whitespace-nowrap cursor-pointer hover:underline ${level.reason ? "text-[var(--warning)]" : "text-[var(--text-secondary)]"}`}
          >
            {level.text}
          </button>
          <div id={`${id}${level.key}`} popover="auto" className="m-auto max-w-xs rounded border border-[var(--border)] bg-[var(--bg-surface)] p-3 text-xs text-[var(--text-primary)] shadow-lg">
            <p className="font-semibold">{level.kind}</p>
            {level.reason && <p className="text-[var(--warning)]">{level.reason}</p>}
            {level.cards.map((c) => (
              <div key={c.name} className="mt-1">
                <p>{c.name}</p>
                <p className="text-[var(--text-secondary)]">{c.source}</p>
                {c.attribution && <p className="text-[var(--text-tertiary)]">{c.attribution}</p>}
              </div>
            ))}
          </div>
        </Fragment>
      ))}
    </div>
  );
}

/** A position is set on a site's page (AnchorMapPanel): the site holding this world, else the list of sites. */
export async function sitePage(worldId: string): Promise<string> {
  const site = await findWorldSite(worldId);
  return site ? `/sites/${encodeURIComponent(site.id)}` : "/sites";
}

/** The site holding this world; null when none does or the sites cannot be read (their list page says why). */
export async function findWorldSite(worldId: string) {
  try {
    const sites = await Promise.all((await listSites()).filter((s) => s.placement_count > 0).map((s) => getSite(s.id)));
    return sites.find((s) => s.placements.some((p) => p.world_id === worldId)) ?? null;
  } catch {
    return null;
  }
}

export default function PlacePath({ worldId, world, selectedEntityId }: {
  worldId: string;
  world: WorldIR | null;
  selectedEntityId: string | null;
}) {
  const { data, error } = useApi(() => getWorldPlace(worldId), [worldId]);
  const router = useRouter();
  const [finding, setFinding] = useState(false);
  const place = async () => {
    setFinding(true);
    router.push(await sitePage(worldId));
  };
  // a reply for the world before is not about this one
  const reply = data?.world_id === worldId ? data : null;
  return (
    <div data-testid="place-path" className="hidden min-w-0 flex-col overflow-hidden text-[10px] leading-4 lg:flex">
      <Row label="Where in the building" levels={physicalPath(world?.entities ?? {}, selectedEntityId)} />
      {error ? (
        <span className="text-[var(--text-tertiary)]">Place unavailable</span>
      ) : reply && !reply.position ? (
        <button type="button" onClick={place} disabled={finding} className="self-start whitespace-nowrap text-[var(--accent)] underline cursor-pointer">Place on map</button>
      ) : reply && reply.administrative.length === 0 ? (
        <span className="whitespace-nowrap text-[var(--text-tertiary)]">{reply.reason}</span>
      ) : (
        <Row label="Where in the world" levels={adminPath(reply?.administrative ?? [])} />
      )}
    </div>
  );
}
