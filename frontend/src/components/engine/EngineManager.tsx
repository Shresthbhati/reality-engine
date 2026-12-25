"use client";

import { useEffect, useState } from "react";
import { getEngines, loadEnginePreferences, saveEnginePreferences, subscribeEnginePreferences } from "@/lib/api/engines";
import type { Engine, EngineProfileState } from "@/lib/studio/engine-model";
import { EngineRow } from "./EngineRow";
import { ProfileSelector } from "./ProfileSelector";

export function EngineManager() {
  const [engines, setEngines] = useState<Engine[]>([]);
  const [state, setState] = useState<EngineProfileState>({ profile: "gpu-6gb", selectedById: {} });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;

    const load = async () => {
      try {
        const data = await getEngines();
        if (!active) return;
        setEngines(data.items);
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load engine catalogue");
      } finally {
        if (!active) return;
        setLoading(false);
      }
    };

    const init = async () => {
      try {
        const prefs = await loadEnginePreferences();
        if (!active) return;
        setState(prefs);
        await load();
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load engine preferences");
        setLoading(false);
      }
    };

    init();
    const unsub = subscribeEnginePreferences(() => {
      loadEnginePreferences()
        .then((updated) => {
          if (!active) return;
          setState(updated);
          setEngines((prev) =>
            prev.map((e) => ({ ...e, selected: updated.selectedById[e.id] ?? e.selected })),
          );
        })
        .catch(() => {
          // Cross-tab preference changes are advisory; ignore transient errors.
        });
    });

    return () => {
      active = false;
      unsub();
    };
  }, []);

  const handleToggle = (engineId: string) => {
    const nextSelected = !engines.find((e) => e.id === engineId)!.selected;
    const next = { ...state.selectedById, [engineId]: nextSelected };
    setState({ ...state, selectedById: next });
    setEngines((prev) =>
      prev.map((e) => (e.id === engineId ? { ...e, selected: nextSelected } : e)),
    );
    saveEnginePreferences({ ...state, selectedById: next }).catch(() => {
      // Persistence failure is non-fatal; the in-memory toggle still applies.
    });
  };

  const grouped = groupBySubsystem(engines);
  const stats = summaryStats(engines);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-12">
        <span className="text-xs" style={{ color: "var(--text-tertiary)" }}>
          Loading engine catalogue…
        </span>
      </div>
    );
  }
  if (error) {
    return (
      <div className="p-4 rounded-lg border text-xs" style={{ background: "var(--bg-elevated)", borderColor: "var(--border)" }}>
        <span role="alert" className="text-error">{error}</span>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3">
        <div className="flex items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
              Engine boundary
            </h2>
            <p className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
              Choose which analysis engines participate in reconstruction. Disabling an optional
              engine never breaks the baseline pipeline; it only removes that engine&rsquo;s output.
            </p>
          </div>
          <ProfileSelector />
        </div>
        <div className="flex items-center justify-between gap-4 text-xs text-[var(--text-secondary)]">
          <span>{stats.available} of {stats.total} available</span>
          <span>{stats.selected} selected</span>
          <span>{stats.skipped} skipped</span>
        </div>
      </div>

      <div className="grid gap-3">
        {Object.entries(grouped).map(([subsystem, items]) => (
          <div key={subsystem} className="border border-border rounded-lg p-3" style={{ background: "var(--bg-base)" }}>
            <h3 className="text-[11px] font-semibold uppercase tracking-wide mb-2.5" style={{ color: "var(--text-tertiary)" }}>
              {subsystem.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
            </h3>
            <div className="flex flex-col gap-1.5">
                {items.map((engine) => (
                  <EngineRow key={engine.id} engine={engine} onChange={handleToggle} />
                ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function groupBySubsystem(engines: Engine[]): Record<string, Engine[]> {
  const grouped: Record<string, Engine[]> = {};
  for (const e of engines) {
    (grouped[e.subsystem] ??= []).push(e);
  }
  return grouped;
}

function summaryStats(engines: Engine[]) {
  const total = engines.length;
  const available = engines.filter((e) => e.available).length;
  const selected = engines.filter((e) => e.selected).length;
  const skipped = engines.filter((e) => e.available && !e.selected).length;
  return { total, available, selected, skipped };
}
