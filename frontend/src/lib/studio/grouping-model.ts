/**
 * Pure entity grouping model for the Studio.
 *
 * Groups are named sets of entity IDs. A group lets users apply visibility,
 * isolation, framing and transform operations to a collection of entities as
 * one unit. No geometry is synthesized: a group is purely a bookkeeping layer
 * over existing entity IDs.
 *
 * All functions are pure and operate on a `GroupingState` record, so they are
 * trivially testable and can be hosted by any state container (zustand, React
 * state, or a future backend sync).
 */

export interface Group {
  id: string;
  name: string;
  /** Member entity IDs (order is stable insertion order). */
  members: string[];
  /** When true, transforming the group applies the same delta to every member. */
  transformTogether: boolean;
  createdAt: number;
}

export interface GroupingState {
  groups: Record<string, Group>;
  /** entityId -> groupId membership index */
  membership: Record<string, string>;
  nextGroupId: number;
}

export const EMPTY_GROUPING: GroupingState = { groups: {}, membership: {}, nextGroupId: 0 };

export function createGrouping(): GroupingState {
  return { ...EMPTY_GROUPING };
}

/** Create a group from member IDs. Returns the new state and the group id. */
export function createGroup(
  state: GroupingState,
  members: string[],
  opts?: { name?: string; transformTogether?: boolean },
): { state: GroupingState; groupId: string } {
  const unique = Array.from(new Set(members.filter(Boolean)));
  if (unique.length === 0) return { state, groupId: "" };
  const groupId = `grp-${state.nextGroupId}`;
  const group: Group = {
    id: groupId,
    name: opts?.name ?? `Group ${state.nextGroupId + 1}`,
    members: unique,
    transformTogether: opts?.transformTogether ?? true,
    createdAt: Date.now(),
  };
  const membership = { ...state.membership };
  for (const m of unique) membership[m] = groupId;
  return {
    state: {
      ...state,
      groups: { ...state.groups, [groupId]: group },
      membership,
      nextGroupId: state.nextGroupId + 1,
    },
    groupId,
  };
}

/** Add entities to an existing group. */
export function addToGroup(
  state: GroupingState,
  groupId: string,
  members: string[],
): GroupingState {
  const group = state.groups[groupId];
  if (!group) return state;
  const existing = new Set(group.members);
  const added = members.filter((m) => !existing.has(m));
  if (added.length === 0) return state;
  const nextMembers = [...group.members, ...added];
  const membership = { ...state.membership };
  for (const m of added) membership[m] = groupId;
  return {
    ...state,
    groups: { ...state.groups, [groupId]: { ...group, members: nextMembers } },
    membership,
  };
}

/** Remove entities from their groups (ungroup members). */
export function removeFromGroup(state: GroupingState, members: string[]): GroupingState {
  let changed = false;
  let membership = state.membership;
  const groups = { ...state.groups };
  for (const m of members) {
    const gid = membership[m];
    if (!gid) continue;
    const group = groups[gid];
    if (!group) continue;
    const nextMembers = group.members.filter((x) => x !== m);
    if (nextMembers.length === 0) {
      // Empty group dissolves.
      delete groups[gid];
    } else {
      groups[gid] = { ...group, members: nextMembers };
    }
    membership = { ...membership };
    delete membership[m];
    changed = true;
  }
  return changed ? { ...state, groups, membership } : state;
}

/** Dissolve entire groups, returning their members ungrouped. */
export function ungroup(state: GroupingState, groupIds: string[]): GroupingState {
  let changed = false;
  let membership = state.membership;
  const groups = { ...state.groups };
  for (const gid of groupIds) {
    const group = groups[gid];
    if (!group) continue;
    for (const m of group.members) {
      membership = { ...membership };
      delete membership[m];
    }
    delete groups[gid];
    changed = true;
  }
  return changed ? { ...state, groups, membership } : state;
}

/** The group containing an entity, or null. */
export function findGroup(state: GroupingState, entityId: string): Group | null {
  const gid = state.membership[entityId];
  if (!gid) return null;
  return state.groups[gid] ?? null;
}

/** Whether an entity belongs to any group. */
export function isGrouped(state: GroupingState, entityId: string): boolean {
  return Boolean(state.membership[entityId]);
}

/** All member IDs of a group, or empty array. */
export function getGroupMembers(state: GroupingState, groupId: string): string[] {
  return state.groups[groupId]?.members ?? [];
}

/** All groups. */
export function getAllGroups(state: GroupingState): Group[] {
  return Object.values(state.groups);
}

/** Rename a group. */
export function renameGroup(state: GroupingState, groupId: string, name: string): GroupingState {
  const group = state.groups[groupId];
  if (!group || group.name === name) return state;
  return {
    ...state,
    groups: { ...state.groups, [groupId]: { ...group, name } },
  };
}

/** Set whether transforming a group applies the same delta to every member. */
export function setGroupTransformTogether(state: GroupingState, groupId: string, value: boolean): GroupingState {
  const group = state.groups[groupId];
  if (!group || group.transformTogether === value) return state;
  return {
    ...state,
    groups: { ...state.groups, [groupId]: { ...group, transformTogether: value } },
  };
}

/** Apply a transform delta (position/rotation/scale) to every member of a group equally. */
export function applyGroupDelta(
  state: GroupingState,
  groupId: string,
  delta: { position?: [number, number, number]; rotation?: [number, number, number]; scale?: [number, number, number] },
): { members: string[]; transforms: Record<string, { position?: [number, number, number]; rotation?: [number, number, number]; scale?: [number, number, number] }> } {
  const group = state.groups[groupId];
  if (!group || !group.transformTogether) return { members: [], transforms: {} };
  const transforms: Record<string, { position?: [number, number, number]; rotation?: [number, number, number]; scale?: [number, number, number] }> = {};
  for (const m of group.members) {
    const t: { position?: [number, number, number]; rotation?: [number, number, number]; scale?: [number, number, number] } = {};
    if (delta.position) t.position = delta.position;
    if (delta.rotation) t.rotation = delta.rotation;
    if (delta.scale) t.scale = delta.scale;
    transforms[m] = t;
  }
  return { members: group.members, transforms };
}
