"use client";

import type { Dispatch, SetStateAction } from "react";
import { positionOf } from "@/lib/inspector/pose";
import {
  Plus,
  X,
  Box,
  Building,
} from "lucide-react";
import type { Entity, WorldIR } from "@/types/worldir";


export function CorrectionFields({
  world,
  entity,
  pos,
  correctionTab,
  posX,
  posY,
  posZ,
  setPosX,
  setPosY,
  setPosZ,
  editedType,
  setEditedType,
  editedLabels,
  setEditedLabels,
  editedBoundaryIds,
  setEditedBoundaryIds,
  editedConnectedRoomIds,
  setEditedConnectedRoomIds,
  editedConnectedLevelIds,
  setEditedConnectedLevelIds,
  selectedWallToAdd,
  setSelectedWallToAdd,
  selectedRoomToAdd,
  setSelectedRoomToAdd,
  selectedLevelToAdd,
  setSelectedLevelToAdd,
}: {
  world: WorldIR | null;
  entity: Entity;
  pos: ReturnType<typeof positionOf>;
  correctionTab: string;
  posX: string;
  posY: string;
  posZ: string;
  setPosX: Dispatch<SetStateAction<string>>;
  setPosY: Dispatch<SetStateAction<string>>;
  setPosZ: Dispatch<SetStateAction<string>>;
  editedType: string;
  setEditedType: Dispatch<SetStateAction<Entity["type"]>>;
  editedLabels: string;
  setEditedLabels: Dispatch<SetStateAction<string>>;
  editedBoundaryIds: string[];
  setEditedBoundaryIds: Dispatch<SetStateAction<string[]>>;
  editedConnectedRoomIds: string[];
  setEditedConnectedRoomIds: Dispatch<SetStateAction<string[]>>;
  editedConnectedLevelIds: string[];
  setEditedConnectedLevelIds: Dispatch<SetStateAction<string[]>>;
  selectedWallToAdd: string;
  setSelectedWallToAdd: Dispatch<SetStateAction<string>>;
  selectedRoomToAdd: string;
  setSelectedRoomToAdd: Dispatch<SetStateAction<string>>;
  selectedLevelToAdd: string;
  setSelectedLevelToAdd: Dispatch<SetStateAction<string>>;
}) {
  return (
    <>
      {/* 1. ROOM BOUNDARY CORRECTION */}
      {correctionTab === "transform" && (
        <div className="space-y-3 pt-1">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold text-[var(--text-secondary)] uppercase tracking-wider">
              Position (metres)
            </span>
            <span className="text-[10px] text-[var(--text-tertiary)] font-mono">
              XYZ offset
            </span>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {(["X", "Y", "Z"] as const).map((axis) => {
              const val = axis === "X" ? posX : axis === "Y" ? posY : posZ;
              const setVal = axis === "X" ? setPosX : axis === "Y" ? setPosY : setPosZ;
              return (
                <div key={axis} className="space-y-1">
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="font-semibold text-[var(--text-secondary)]">{axis}</span>
                    <div className="flex gap-0.5">
                      <button
                        type="button"
                        onClick={() => setVal((v) => (Number(v || 0) - 0.1).toFixed(2))}
                        className="px-1 text-[9px] rounded bg-[var(--surface-hover)] hover:bg-[var(--surface-active)] cursor-pointer"
                        title="-0.1m"
                      >
                        -
                      </button>
                      <button
                        type="button"
                        onClick={() => setVal((v) => (Number(v || 0) + 0.1).toFixed(2))}
                        className="px-1 text-[9px] rounded bg-[var(--surface-hover)] hover:bg-[var(--surface-active)] cursor-pointer"
                        title="+0.1m"
                      >
                        +
                      </button>
                    </div>
                  </div>
                  <input
                    type="number"
                    step="0.05"
                    aria-label={`${axis} position`}
                    value={val}
                    onChange={(e) => setVal(e.target.value)}
                    className="w-full h-7 px-1.5 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] font-mono focus:border-[var(--accent)] focus:outline-none"
                  />
                </div>
              );
            })}
          </div>
      <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              onClick={() => {
                const x = Number(posX || 0);
                const y = Number(posY || 0);
                const z = Number(posZ || 0);
                window.dispatchEvent(
                  new CustomEvent("preview-correction", {
                    detail: {
                      entityId: entity.id,
                      transform: { position: { x, y, z } },
                    },
                  })
                );
              }}
              className="flex-1 h-7 rounded text-xs font-semibold bg-[var(--accent)]/15 text-[var(--accent)] hover:bg-[var(--accent)]/25 transition-colors cursor-pointer"
            >
              Preview Transform
            </button>
            <button
              type="button"
              onClick={() => {
                setPosX(pos?.x !== undefined ? String(pos.x) : "");
                setPosY(pos?.y !== undefined ? String(pos.y) : "");
                setPosZ(pos?.z !== undefined ? String(pos.z) : "");
                window.dispatchEvent(new CustomEvent("clear-correction-preview"));
              }}
              className="px-2 h-7 rounded text-xs text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] transition-colors cursor-pointer"
            >
              Reset
            </button>
          </div>
        </div>
      )}

      {correctionTab === "boundary" && (
        <div className="space-y-2.5">
          <div>
            <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider block mb-1">
              Enclosing Boundary Walls
            </label>
            {editedBoundaryIds.length === 0 ? (
              <p className="text-[11px] text-[var(--text-tertiary)] italic">No boundary walls assigned yet.</p>
            ) : (
              <div className="flex flex-wrap gap-1 mb-2">
                {editedBoundaryIds.map((wId) => (
                  <span
                    key={wId}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[var(--warning)]/20 text-[var(--warning)] border border-[var(--warning)]/40 text-[10px] font-mono"
                  >
                    <span>{wId}</span>
                    <button
                      type="button"
                      aria-label={`Remove boundary wall ${wId}`}
                      onClick={() => setEditedBoundaryIds(editedBoundaryIds.filter((id) => id !== wId))}
                      className="hover:text-[var(--error)] cursor-pointer"
                    >
                      <X className="w-2.5 h-2.5" />
                    </button>
                  </span>
                ))}
              </div>
            )}

            <div className="flex gap-1.5 mt-1">
              <select
                aria-label="Select wall to add"
                value={selectedWallToAdd}
                onChange={(e) => setSelectedWallToAdd(e.target.value)}
                className="flex-1 h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none cursor-pointer"
              >
                <option value="">Select wall from WorldIR to add...</option>
                {Object.entries(world?.entities || {})
                  .filter(([id, e]) => (e.type === "wall" || id.startsWith("wall")) && !editedBoundaryIds.includes(id))
                  .map(([id]) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
              </select>
              <button
                type="button"
                disabled={!selectedWallToAdd}
                onClick={() => {
                  if (selectedWallToAdd && !editedBoundaryIds.includes(selectedWallToAdd)) {
                    setEditedBoundaryIds([...editedBoundaryIds, selectedWallToAdd]);
                    setSelectedWallToAdd("");
                  }
                }}
                className="px-2.5 h-7 rounded bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] text-[var(--accent)] border border-[var(--border)] text-xs flex items-center gap-1 cursor-pointer disabled:opacity-40"
              >
                <Plus className="w-3 h-3" />
                <span>Add</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 2. CORRIDOR CONNECTED ROOMS CORRECTION */}
      {correctionTab === "connected_rooms" && (
        <div className="space-y-2.5">
          <div>
            <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider block mb-1">
              Connected Rooms & Spaces
            </label>
            {editedConnectedRoomIds.length === 0 ? (
              <p className="text-[11px] text-[var(--text-tertiary)] italic">No connected rooms linked yet.</p>
            ) : (
              <div className="flex flex-wrap gap-1 mb-2">
                {editedConnectedRoomIds.map((rId) => (
                  <span
                    key={rId}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 text-[10px] font-mono"
                  >
                    <span>{rId}</span>
                    <button
                      type="button"
                      aria-label={`Remove connected room ${rId}`}
                      onClick={() => setEditedConnectedRoomIds(editedConnectedRoomIds.filter((id) => id !== rId))}
                      className="hover:text-[var(--error)] cursor-pointer"
                    >
                      <X className="w-2.5 h-2.5" />
                    </button>
                  </span>
                ))}
              </div>
            )}

            <div className="flex gap-1.5 mt-1">
              <select
                aria-label="Select room to connect"
                value={selectedRoomToAdd}
                onChange={(e) => setSelectedRoomToAdd(e.target.value)}
                className="flex-1 h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none cursor-pointer"
              >
                <option value="">Select room to connect...</option>
                {Object.entries(world?.entities || {})
                  .filter(([id, e]) => (e.type === "room" || id.startsWith("room")) && id !== entity.id && !editedConnectedRoomIds.includes(id))
                  .map(([id]) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
              </select>
              <button
                type="button"
                disabled={!selectedRoomToAdd}
                onClick={() => {
                  if (selectedRoomToAdd && !editedConnectedRoomIds.includes(selectedRoomToAdd)) {
                    setEditedConnectedRoomIds([...editedConnectedRoomIds, selectedRoomToAdd]);
                    setSelectedRoomToAdd("");
                  }
                }}
                className="px-2.5 h-7 rounded bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] text-[var(--accent)] border border-[var(--border)] text-xs flex items-center gap-1 cursor-pointer disabled:opacity-40"
              >
                <Plus className="w-3 h-3" />
                <span>Add</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 3. OPENING CLASSIFICATION (DOOR VS WINDOW) */}
      {correctionTab === "opening" && (
        <div className="space-y-2.5">
          <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider block">Opening Classification</label>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => setEditedType("door")}
              className={`py-2 rounded border text-xs font-mono font-medium flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                editedType === "door"
                  ? "bg-[var(--success)]/20 border-[var(--success)] text-[var(--success)]"
                  : "bg-[var(--bg-surface)] border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Building className="w-3.5 h-3.5" />
              <span>Door (Passage)</span>
            </button>
            <button
              type="button"
              onClick={() => setEditedType("window")}
              className={`py-2 rounded border text-xs font-mono font-medium flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                editedType === "window"
                  ? "bg-[var(--info)]/20 border-[var(--info)] text-[var(--info)]"
                  : "bg-[var(--bg-surface)] border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Box className="w-3.5 h-3.5" />
              <span>Window (Glazing)</span>
            </button>
          </div>
        </div>
      )}

      {/* 4. STAIR LEVEL CONNECTIONS */}
      {correctionTab === "stair_levels" && (
        <div className="space-y-2.5">
          <div>
            <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider block mb-1">
              Connected Levels / Storeys
            </label>
            {editedConnectedLevelIds.length === 0 ? (
              <p className="text-[11px] text-[var(--text-tertiary)] italic">No connected levels assigned yet.</p>
            ) : (
              <div className="flex flex-wrap gap-1 mb-2">
                {editedConnectedLevelIds.map((lvlId) => (
                  <span
                    key={lvlId}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[var(--purple)]/20 text-[var(--purple)] border border-[var(--purple)]/40 text-[10px] font-mono"
                  >
                    <span>{lvlId}</span>
                    <button
                      type="button"
                      aria-label={`Remove connected level ${lvlId}`}
                      onClick={() => setEditedConnectedLevelIds(editedConnectedLevelIds.filter((id) => id !== lvlId))}
                      className="hover:text-[var(--error)] cursor-pointer"
                    >
                      <X className="w-2.5 h-2.5" />
                    </button>
                  </span>
                ))}
              </div>
            )}

            <div className="flex gap-1.5 mt-1">
              <select
                aria-label="Select level to connect"
                value={selectedLevelToAdd}
                onChange={(e) => setSelectedLevelToAdd(e.target.value)}
                className="flex-1 h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none cursor-pointer"
              >
                <option value="">Select storey/level to connect...</option>
                {Object.entries(world?.entities || {})
                  .filter(
                    ([id, e]) =>
                      (e.type === "storey" || e.type === "level" || id.startsWith("storey") || id.startsWith("level")) &&
                      !editedConnectedLevelIds.includes(id)
                  )
                  .map(([id]) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
              </select>
              <button
                type="button"
                disabled={!selectedLevelToAdd}
                onClick={() => {
                  if (selectedLevelToAdd && !editedConnectedLevelIds.includes(selectedLevelToAdd)) {
                    setEditedConnectedLevelIds([...editedConnectedLevelIds, selectedLevelToAdd]);
                    setSelectedLevelToAdd("");
                  }
                }}
                className="px-2.5 h-7 rounded bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] text-[var(--purple)] border border-[var(--border)] text-xs flex items-center gap-1 cursor-pointer disabled:opacity-40"
              >
                <Plus className="w-3 h-3" />
                <span>Add</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 5. CLASSIFICATION & LABELS (FOR GENERAL OR ROOM/CORRIDOR CLASSIFICATION TAB) */}
      {correctionTab === "classification" && (
        <div className="space-y-2.5">
          <div className="space-y-1">
            <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider">Semantic Classification</label>
            <select
              aria-label="Semantic Classification"
              value={editedType}
              onChange={(e) => setEditedType(e.target.value)}
              className="w-full h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none cursor-pointer"
            >
              <option value="room">Room (Enclosed Space)</option>
              <option value="corridor">Corridor (Circulation Space)</option>
              <option value="wall">Wall (Vertical Partition)</option>
              <option value="door">Door (Passage Opening)</option>
              <option value="window">Window (Glazing Opening)</option>
              <option value="floor">Floor (Walking Surface)</option>
              <option value="ceiling">Ceiling (Upper Boundary)</option>
              <option value="stairs">Stair (Circulation Element)</option>
              <option value="roof">Roof (Exterior Covering)</option>
              <option value="column">Column (Vertical Structural Member)</option>
              <option value="beam">Beam (Horizontal Structural Member)</option>
              <option value="object">Object (Furniture / Equipment)</option>
            </select>
          </div>

          <div className="space-y-1">
            <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider">Semantic Labels</label>
            <input
              type="text"
              aria-label="Semantic Labels"
              value={editedLabels}
              onChange={(e) => setEditedLabels(e.target.value)}
              placeholder="e.g. office, meeting_room, primary_corridor"
              className="w-full h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--accent)] focus:outline-none font-mono"
            />
          </div>
        </div>
      )}
    </>
  );
}
