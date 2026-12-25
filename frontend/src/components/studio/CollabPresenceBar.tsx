"use client";

import React from "react";
import {
  MapPin,
  MessageSquare,
} from "lucide-react";

export interface CollabPresenceBarProps {
  activeMarkupCount: number;
  onOpenMarkups: () => void;
  onAddPin: () => void;
  isPinModeActive?: boolean;
}

export function CollabPresenceBar({
  activeMarkupCount,
  onOpenMarkups,
  onAddPin,
  isPinModeActive = false,
}: CollabPresenceBarProps) {
  return (
    <div
      role="region"
      aria-label="Spatial markups"
      className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-studio-surface/90 backdrop-blur-md border border-studio-border/80 shadow-lg pointer-events-auto"
    >
      {/* Actions */}
      <div className="flex items-center gap-1.5">
        {/* Drop Pin Mode Toggle */}
        <button
          type="button"
          onClick={onAddPin}
          title={isPinModeActive ? "Click 3D surface to place pin" : "Drop Spatial Pin"}
          className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium border transition-colors ${
            isPinModeActive
              ? "bg-studio-accent text-studio-surface border-studio-accent shadow-sm"
              : "bg-studio-panel/80 hover:bg-studio-border/30 text-studio-text border-studio-border/60"
          }`}
        >
          <MapPin className="w-3 h-3" />
          <span className="hidden md:inline">
            {isPinModeActive ? "Placing Pin..." : "Add Pin"}
          </span>
        </button>

        {/* Markups List Button */}
        <button
          type="button"
          onClick={onOpenMarkups}
          title="Open Spatial Markups & BCF Issues"
          className="flex items-center gap-1.5 px-2 py-1 rounded-md text-xs font-medium bg-studio-panel/80 hover:bg-studio-border/30 text-studio-text border border-studio-border/60 transition-colors"
        >
          <MessageSquare className="w-3 h-3 text-studio-muted" />
          <span className="hidden sm:inline">Markups</span>
          {activeMarkupCount > 0 && (
            <span className="px-1.5 py-0.2 rounded-full text-[10px] font-mono bg-studio-border text-studio-text">
              {activeMarkupCount}
            </span>
          )}
        </button>
      </div>
    </div>
  );
}
