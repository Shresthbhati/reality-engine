"use client";

import { useState } from "react";
import { type Engine } from "@/lib/studio/engine-model";

type EngineRowProps = {
  engine: Engine;
  onChange: (engineId: string) => void;
};

export function EngineRow({ engine, onChange }: EngineRowProps) {
  const [toggling, setToggling] = useState(false);

  const canToggle = !engine.essential && engine.available;
  const isSelected = engine.selected && engine.available;

  const handleToggle = async () => {
    if (!canToggle || toggling) return;
    setToggling(true);
    try {
      onChange(engine.id);
    } catch (err) {
      console.error(err);
    } finally {
      setToggling(false);
    }
  };

  return (
    <div className="group border border-border rounded-lg p-3" style={{ background: "var(--bg-base)" }}>
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0">
          <div className="flex items-baseline gap-2">
            <span className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
              {engine.name}
            </span>
            {engine.available ? (
              <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded text-[var(--accent)] border border-[var(--accent)]/30">
                available
              </span>
            ) : (
              <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded text-[var(--text-tertiary)] border border-[var(--border)]/50">
                unavailable
              </span>
            )}
          </div>
          <p className="text-[11px]" style={{ color: "var(--text-secondary)", marginTop: 2 }}>
            {engine.role}
          </p>
          <div className="flex items-center gap-1.5 mt-1.5 text-[10px]">
            <span className="font-mono" style={{ color: "var(--text-tertiary)" }}>{engine.subsystem}</span>
            <span className="font-mono" style={{ color: "var(--text-tertiary)" }}>{engine.hardwareTier}</span>
            <span className="font-mono" style={{ color: "var(--text-tertiary)" }}>{engine.verificationStatus}</span>
          </div>
        </div>
        <div className="flex flex-col items-end gap-2">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-mono font-semibold" style={{ color: "var(--text-secondary)" }}>
              {engine.vramMb} MB VRAM
            </span>
            {engine.available ? (
              <button
                type="button"
                role="switch"
                aria-checked={isSelected}
                aria-label={`Toggle ${engine.name}`}
                disabled={toggling || !canToggle}
                onClick={handleToggle}
                className="w-10 h-6 rounded-full shrink-0 relative transition-colors disabled:opacity-50 disabled:pointer-events-none"
                style={{
                  background: isSelected ? "var(--accent)" : "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                }}
              >
                <span
                  className="absolute top-0.5 w-4 h-4 rounded-full transition-transform"
                  style={{
                    background: isSelected ? "var(--bg-base)" : "var(--text-tertiary)",
                    transform: isSelected ? "translateX(18px)" : "translateX(2px)",
                  }}
                />
              </button>
            ) : (
              <span className="text-[10px] text-[var(--text-tertiary)]">fixed</span>
            )}
          </div>
          {engine.reason && (
            <p className="text-[10px] text-[var(--text-tertiary)]" title={engine.reason}>
              {engine.reason}
            </p>
          )}
        </div>
      </div>
      {engine.notes && (
        <p className="mt-1.5 text-[10px] italic" style={{ color: "var(--text-tertiary)" }}>
          {engine.notes}
        </p>
      )}
    </div>
  );
}
