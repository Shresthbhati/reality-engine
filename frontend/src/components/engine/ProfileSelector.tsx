"use client";

import { useEffect, useState } from "react";
import { loadEnginePreferences, saveEnginePreferences, subscribeEnginePreferences } from "@/lib/api/engines";
import type { EngineProfile } from "@/lib/studio/engine-model";

export function ProfileSelector() {
  const [profile, setProfile] = useState<EngineProfile>("gpu-6gb");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    loadEnginePreferences()
      .then((pstate) => {
        if (!active) return;
        setProfile(pstate.profile);
        setLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load engine profile");
        setLoading(false);
      });
    const unsub = subscribeEnginePreferences(() => {
      loadEnginePreferences()
        .then((pstate) => {
          if (!active) return;
          setProfile(pstate.profile);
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

  const handleChange = (next: string) => {
    const profile = next as EngineProfile;
    setProfile(profile);
    saveEnginePreferences({ profile, selectedById: {} }).catch((err) => {
      setError(err instanceof Error ? err.message : "Failed to save engine profile");
    });
  };

  if (loading) {
    return <span className="text-xs" style={{ color: "var(--text-tertiary)" }}>Loading engine profile…</span>;
  }
  if (error) {
    return <span className="text-xs text-error" role="alert">{error}</span>;
  }

  return (
    <div className="flex items-center gap-3">
      <span className="text-xs font-medium" style={{ color: "var(--text-secondary)" }}>Engine profile</span>
      <select
        aria-label="Engine profile"
        value={profile}
        onChange={(e) => handleChange(e.target.value)}
        className="text-xs px-2 py-1 rounded border"
        style={{
          background: "var(--bg-base)",
          borderColor: "var(--border)",
          color: "var(--text-primary)",
        }}
      >
        <option value="gpu-6gb">6&nbsp;GB GPU</option>
        <option value="cpu-only">CPU only</option>
        <option value="manual">Manual</option>
      </select>
    </div>
  );
}
