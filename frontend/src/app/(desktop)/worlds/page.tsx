import { Suspense } from "react";
import Link from "next/link";
import { Plus } from "lucide-react";
import PageHeader from "@/components/ui/PageHeader";
import StateBlock, { RefreshRetryBlock } from "@/components/ui/StateBlock";
import WorldCard from "@/components/ui/WorldCard";
import { isApiError, listWorlds, type WorldRow } from "@/lib/api";

export default async function WorldsPage({
  searchParams,
}: {
  searchParams: Promise<{ status?: string }>;
}) {
  const { status: rawStatus } = await searchParams;
  const status = rawStatus === "archived" || rawStatus === "trash" ? rawStatus : "active";

  const tabs: Array<{ id: "active" | "archived" | "trash"; label: string; href: string }> = [
    { id: "active", label: "Active Worlds", href: "/worlds" },
    { id: "archived", label: "Archived", href: "/worlds?status=archived" },
    { id: "trash", label: "Trash", href: "/worlds?status=trash" },
  ];

  return (
    <div className="flex flex-col h-full">
      <PageHeader
        title="Worlds"
        action={
          <Link
            href="/worlds/new"
            className="flex items-center gap-1.5 text-sm font-medium px-3 h-8 rounded-md transition-colors"
            style={{
              background: "var(--accent-subtle)",
              color: "var(--accent)",
              border: "1px solid var(--accent-border)",
            }}
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Create World</span>
          </Link>
        }
      />

      {/* Status Filter Tabs */}
      <div className="flex items-center gap-2 px-6 pt-4 border-b border-line-subtle">
        {tabs.map((tab) => {
          const isActive = status === tab.id;
          return (
            <Link
              key={tab.id}
              href={tab.href}
              className={`px-3 py-1.5 text-xs font-medium rounded-t-md transition-colors border-b-2 -mb-px ${
                isActive
                  ? "border-accent text-fg bg-elevated/40"
                  : "border-transparent text-fg-muted hover:text-fg hover:border-line"
              }`}
            >
              {tab.label}
            </Link>
          );
        })}
      </div>

      <Suspense
        key={status}
        fallback={
          <div className="mx-6 mt-4">
            <StateBlock kind="loading" title="Loading worlds…" />
          </div>
        }
      >
        <WorldList status={status} />
      </Suspense>
    </div>
  );
}

async function WorldList({ status }: { status: "active" | "archived" | "trash" }) {
  let worlds: WorldRow[] = [];
  let failure: string | null = null;
  try {
    worlds = (await listWorlds(status)).rows;
  } catch (err) {
    failure = isApiError(err) ? err.describe() : (err as Error).message;
  }

  return (
    <>
      {failure ? (
        <div className="mx-6 mt-4">
          <RefreshRetryBlock title="Couldn't load worlds." loadingTitle="Loading worlds…" reason={failure} />
        </div>
      ) : worlds.length === 0 ? (
        <div className="flex flex-1 items-center justify-center p-6">
          <StateBlock
            kind="empty"
            title={
              status === "trash"
                ? "Trash is empty."
                : status === "archived"
                ? "No archived worlds."
                : "No worlds yet."
            }
            action={status === "active" ? { label: "New capture", href: "/capture" } : undefined}
          />
        </div>
      ) : (
        <div
          className="grid gap-4 p-6"
          style={{ gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))" }}
        >
          {worlds.map((w) => (
            <WorldCard key={w.id} world={w} statusView={status} />
          ))}
        </div>
      )}
    </>
  );
}
