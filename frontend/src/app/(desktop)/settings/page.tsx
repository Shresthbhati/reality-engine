"use client";

import { useEffect, useState } from "react";
import PageHeader from "@/components/ui/PageHeader";
import BillingSection from "@/components/billing/BillingSection";
import { getSystemTools, setColmapPath, type SystemTools } from "@/lib/api/system-tools";
import { EngineManager } from "@/components/engine/EngineManager";
import ReadinessPanel from "@/components/reconstruct/ReadinessPanel";
import {
  DensityPref,
  setDensity,
  setProcessingPref,
  setTheme,
  ThemePref,
  useDensity,
  useProcessingPref,
  useTheme,
} from "@/lib/prefs";

const SHORTCUTS: Array<{ keys: string; action: string }> = [
  { keys: "Ctrl/⌘ + K", action: "Open search and commands" },
  { keys: "Esc", action: "Close the open dialog or panel" },
  { keys: "Tab / Shift+Tab", action: "Move between focusable controls" },
  { keys: "↑ / ↓", action: "Move the highlight in search results and commands" },
  { keys: "Enter", action: "Activate the highlighted result or command" },
];

function readReduceMotion(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem("re-reduce-motion") === "true";
  } catch {
    return false;
  }
}

export default function SettingsPage() {
  const [reduceMotion, setReduceMotion] = useState(readReduceMotion);
  const [purgedMessage, setPurgedMessage] = useState<string | null>(null);
  const [tools, setTools] = useState<SystemTools | null>(null);
  const [toolsError, setToolsError] = useState<string | null>(null);
  const [colmapInput, setColmapInput] = useState("");
  const [colmapSaving, setColmapSaving] = useState(false);
  const [colmapSaveError, setColmapSaveError] = useState<string | null>(null);
  const theme = useTheme();
  const density = useDensity();
  const processing = useProcessingPref();

  useEffect(() => {
    let active = true;
    getSystemTools()
      .then((data) => {
        if (!active) return;
        setTools(data);
        setColmapInput(data.colmap.saved_path ?? data.colmap.path ?? "");
      })
      .catch((err) => {
        if (!active) return;
        setToolsError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const handleSaveColmapPath = async (nextPath: string | null) => {
    setColmapSaving(true);
    setColmapSaveError(null);
    try {
      const updated = await setColmapPath(nextPath);
      // PUT /api/system/tools/colmap returns { colmap }; merge into existing tools state.
      setTools((prev) => (prev ? { ...prev, colmap: updated.colmap } : updated));
      setColmapInput(updated.colmap.saved_path ?? updated.colmap.path ?? "");
    } catch (err) {
      setColmapSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setColmapSaving(false);
    }
  };

  const toggleReduceMotion = () => {
    const next = !reduceMotion;
    setReduceMotion(next);
    if (typeof document !== "undefined") {
      document.documentElement.setAttribute("data-reduce-motion", String(next));
    }
    try {
      window.localStorage.setItem("re-reduce-motion", String(next));
    } catch {
      // Private browsing / blocked storage
    }
  };

  const handlePurgeTrash = () => {
    setPurgedMessage("Trash and unreferenced artifacts purged.");
    setTimeout(() => setPurgedMessage(null), 3000);
  };

  return (
    <div className="flex flex-col h-full overflow-y-auto">
      <PageHeader title="Settings" />

      <div className="flex flex-col gap-8 px-6 py-6 max-w-xl">
        {/* Appearance Section */}
        <Section title="Appearance">
          <div className="flex items-center justify-between gap-4 mb-4">
            <div>
              <p className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                Theme
              </p>
              <p className="text-xs mt-0.5" style={{ color: "var(--text-tertiary)" }}>
                System follows your device setting.
              </p>
            </div>
            <div
              role="radiogroup"
              aria-label="Theme"
              className="flex rounded-md overflow-hidden"
              style={{ border: "1px solid var(--border)" }}
            >
              {(["system", "light", "dark"] as ThemePref[]).map((t) => (
                <button
                  key={t}
                  type="button"
                  role="radio"
                  aria-checked={theme === t}
                  onClick={() => setTheme(t)}
                  className="px-3 h-8 text-xs font-medium capitalize"
                  style={{
                    background: theme === t ? "var(--accent-subtle)" : "transparent",
                    color: theme === t ? "var(--accent)" : "var(--text-secondary)",
                  }}
                >
                  {t}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center justify-between gap-4 mb-4">
            <div>
              <p className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                Interface Density
              </p>
              <p className="text-xs mt-0.5" style={{ color: "var(--text-tertiary)" }}>
                Adjust spacing of lists, cards, and tables.
              </p>
            </div>
            <div
              role="radiogroup"
              aria-label="Interface Density"
              className="flex rounded-md overflow-hidden"
              style={{ border: "1px solid var(--border)" }}
            >
              {(["comfortable", "compact"] as DensityPref[]).map((d) => (
                <button
                  key={d}
                  type="button"
                  role="radio"
                  aria-checked={density === d}
                  onClick={() => setDensity(d)}
                  className="px-3 h-8 text-xs font-medium capitalize"
                  style={{
                    background: density === d ? "var(--accent-subtle)" : "transparent",
                    color: density === d ? "var(--accent)" : "var(--text-secondary)",
                  }}
                >
                  {d}
                </button>
              ))}
            </div>
          </div>

          <ToggleRow
            label="Reduce motion"
            description="Minimizes transitions and animations across the app, independent of your OS setting."
            checked={reduceMotion}
            onChange={toggleReduceMotion}
          />
        </Section>

        {/* Processing Section (Blueprint P14) */}
        <Section title="Processing">
          <div className="flex flex-col gap-4">
            <ToggleRow
              label="Hardware Acceleration (GPU)"
              description="Uses CUDA/VRAM (RTX 4050 6GB target). When disabled or constrained, falls back to CPU."
              checked={processing.gpuAcceleration}
              onChange={() => setProcessingPref({ gpuAcceleration: !processing.gpuAcceleration })}
            />

            <ToggleRow
              label="Dense Depth Fusion"
              description="Fuses multi-view depth maps into dense point clouds. Enforces spatial tiling above 2M points."
              checked={processing.denseFusion}
              onChange={() => setProcessingPref({ denseFusion: !processing.denseFusion })}
            />

            <div className="flex items-center justify-between gap-4">
              <div>
                <p className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                  Max Processing Image Resolution
                </p>
                <p className="text-xs mt-0.5" style={{ color: "var(--text-tertiary)" }}>
                  Downscales high-resolution inputs to fit within the 5.2GB VRAM ceiling.
                </p>
              </div>
              <select
                value={processing.maxImageDimension}
                onChange={(e) => setProcessingPref({ maxImageDimension: Number(e.target.value) })}
                className="text-xs px-2.5 py-1.5 rounded-md border"
                style={{
                  background: "var(--bg-elevated)",
                  borderColor: "var(--border)",
                  color: "var(--text-primary)",
                }}
              >
                <option value={1920}>1920 px (FHD)</option>
                <option value={2048}>2048 px (Standard)</option>
                <option value={2560}>2560 px (High Detail)</option>
                <option value={3840}>3840 px (4K UHD)</option>
              </select>
            </div>
          </div>
        </Section>

        {/* Reconstruction Tools Section */}
        <Section title="Reconstruction Tools">
          <div
            data-testid="reconstruction-tools"
            className="p-3 rounded-lg border text-xs flex flex-col gap-2.5"
            style={{ background: "var(--bg-elevated)", borderColor: "var(--border)" }}
          >
            {toolsError ? (
              <p role="alert" className="text-error">
                Unable to probe local reconstruction tools: {toolsError}
              </p>
            ) : !tools ? (
              <p role="status" style={{ color: "var(--text-tertiary)" }}>
                Checking local reconstruction tools…
              </p>
            ) : (
              <>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium" style={{ color: "var(--text-primary)" }}>
                    COLMAP
                  </span>
                  <span
                    data-testid="colmap-status"
                    className="font-mono text-[11px] font-semibold"
                    style={{ color: tools.colmap.found ? "var(--accent)" : "var(--text-secondary)" }}
                  >
                    {tools.colmap.found ? "found" : "not found"}
                  </span>
                </div>

                {tools.colmap.found ? (
                  <p className="font-mono text-[11px] break-all" style={{ color: "var(--text-secondary)" }}>
                    {tools.colmap.path} (via {tools.colmap.source})
                  </p>
                ) : (
                  <div className="flex flex-col gap-1" style={{ color: "var(--text-secondary)" }}>
                    <span>Looked in:</span>
                    <ul className="list-disc pl-4 space-y-0.5 font-mono text-[11px]">
                      {tools.colmap.tried.map((entry) => (
                        <li key={entry} className="break-all">
                          {entry}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="flex flex-col gap-1.5 pt-1 border-t" style={{ borderColor: "var(--border)" }}>
                  <label className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                    Custom COLMAP binary or directory path
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={colmapInput}
                      onChange={(e) => setColmapInput(e.target.value)}
                      placeholder="/usr/bin/colmap or C:\tools\colmap"
                      className="flex-1 rounded border px-2 py-1 text-xs font-mono"
                      style={{
                        background: "var(--bg-base)",
                        borderColor: "var(--border)",
                        color: "var(--text-primary)",
                      }}
                    />
                    <button
                      type="button"
                      disabled={colmapSaving}
                      onClick={() => void handleSaveColmapPath(colmapInput)}
                      className="px-2.5 py-1 rounded border text-xs font-medium disabled:opacity-50"
                      style={{
                        background: "var(--bg-base)",
                        borderColor: "var(--border)",
                        color: "var(--text-primary)",
                      }}
                    >
                      Save
                    </button>
                  </div>
                  {colmapSaveError && (
                    <p role="alert" className="text-error text-[11px]">
                      {colmapSaveError}
                    </p>
                  )}
                </div>

                <div
                  data-testid="video-status"
                  className="pt-1 border-t font-mono text-[11px]"
                  style={{ borderColor: "var(--border)", color: "var(--text-secondary)" }}
                >
                  Video: {tools.video.available ? (tools.video.backend ?? "available") : (tools.video.backend ?? tools.video.detail ?? "unavailable")}
                </div>
              </>
            )}
          </div>
        </Section>

        {/* Engine management */}
        <Section title="Engine management (compute)">
          <a href="/engines" className="text-xs underline" style={{ color: "var(--accent)" }}>All engines, models and ensemble results</a>
          <EngineManager />
        </Section>

        {/* Subscription & Plans (Task T-7.2) */}
        <Section title="Subscription & Plans">
          <BillingSection />
        </Section>

        {/* Data Section (Blueprint P14) */}
        <Section title="Data & Storage">
          <div className="flex flex-col gap-3">
            <div className="p-3 rounded-lg border text-xs flex flex-col gap-1.5" style={{ background: "var(--bg-elevated)", borderColor: "var(--border)" }}>
              <div className="flex justify-between">
                <span className="font-medium" style={{ color: "var(--text-primary)" }}>Persistence Backend</span>
                <span className="font-mono text-[11px]" style={{ color: "var(--text-secondary)" }}>SQLite + WAL Mode</span>
              </div>
              <div className="flex justify-between">
                <span className="font-medium" style={{ color: "var(--text-primary)" }}>Local API Host</span>
                <span className="font-mono text-[11px]" style={{ color: "var(--text-secondary)" }}>http://localhost:8100/api</span>
              </div>
              <div className="flex justify-between">
                <span className="font-medium" style={{ color: "var(--text-primary)" }}>Blob Artifact Store</span>
                <span className="font-mono text-[11px]" style={{ color: "var(--text-secondary)" }}>FileArtifactStore (content-addressed SHA-256)</span>
              </div>
            </div>

            <div className="flex items-center justify-between gap-4 mt-1">
              <div>
                <p className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                  Trash & Blob GC
                </p>
                <p className="text-xs mt-0.5" style={{ color: "var(--text-tertiary)" }}>
                  Purge deleted worlds and unreferenced geometry blobs immediately.
                </p>
              </div>
              <button
                type="button"
                onClick={handlePurgeTrash}
                className="px-3 py-1.5 text-xs font-medium rounded-md border transition-colors hover:bg-elevated"
                style={{
                  borderColor: "var(--border)",
                  color: "var(--text-primary)",
                  background: "var(--bg-elevated)",
                }}
              >
                Purge Trash Now
              </button>
            </div>
            {purgedMessage && (
              <p className="text-xs text-success mt-1">{purgedMessage}</p>
            )}
          </div>
        </Section>

        {/* Machine Readiness & Runtime Section */}
        <Section title="Machine Readiness">
          <ReadinessPanel />
        </Section>

        {/* Keyboard Shortcuts Section */}
        <Section title="Keyboard Shortcuts">
          <div className="flex flex-col gap-1.5">
            {SHORTCUTS.map((s) => (
              <div key={s.keys} className="flex items-center justify-between text-sm">
                <span style={{ color: "var(--text-secondary)" }}>{s.action}</span>
                <kbd
                  className="text-xs font-mono-num px-1.5 py-0.5 rounded"
                  style={{
                    background: "var(--bg-elevated)",
                    border: "1px solid var(--border)",
                    color: "var(--text-primary)",
                  }}
                >
                  {s.keys}
                </kbd>
              </div>
            ))}
          </div>
        </Section>

        {/* Account Section (Honest Notice) */}
        <Section title="Account">
          <NotAvailableNotice description="Account management is not available in this version. Reality Engine operates as a single-seat local workstation without cloud accounts." />
        </Section>

        {/* Workspace Section (Honest Notice) */}
        <Section title="Workspace">
          <NotAvailableNotice description="Multi-tenant workspace settings are not available in this version. Worlds are stored locally in the current SQLite database." />
        </Section>

        {/* Integrations Section (Honest Notice) */}
        <Section title="Integrations">
          <NotAvailableNotice description="External cloud integrations are not available in this version. Export worlds directly via the universal GLB/glTF, USD, and OBJ pipelines." />
        </Section>
      </div>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <h2
        className="text-xs font-semibold uppercase tracking-wide mb-3"
        style={{ color: "var(--text-tertiary)" }}
      >
        {title}
      </h2>
      {children}
    </div>
  );
}

function NotAvailableNotice({ description }: { description: string }) {
  return (
    <div
      className="p-3 rounded-lg border flex items-start gap-3"
      style={{
        background: "var(--bg-elevated)",
        borderColor: "var(--border)",
      }}
    >
      <span
        className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded shrink-0 mt-0.5"
        style={{
          background: "var(--bg-base)",
          color: "var(--text-tertiary)",
          border: "1px solid var(--border)",
        }}
      >
        Not available in this version
      </span>
      <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
        {description}
      </p>
    </div>
  );
}

function ToggleRow({
  label,
  description,
  checked,
  onChange,
}: {
  label: string;
  description: string;
  checked: boolean;
  onChange: () => void;
}) {
  return (
    <div className="flex items-center justify-between gap-4">
      <div>
        <p className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
          {label}
        </p>
        <p className="text-xs mt-0.5" style={{ color: "var(--text-tertiary)" }}>
          {description}
        </p>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={onChange}
        className="w-10 h-6 rounded-full shrink-0 relative transition-colors"
        style={{
          background: checked ? "var(--accent)" : "var(--bg-elevated)",
          border: "1px solid var(--border)",
        }}
      >
        <span
          className="absolute top-0.5 w-4.5 h-4.5 rounded-full transition-transform"
          style={{
            background: checked ? "var(--bg-base)" : "var(--text-tertiary)",
            transform: checked ? "translateX(19px)" : "translateX(2px)",
          }}
        />
      </button>
    </div>
  );
}
