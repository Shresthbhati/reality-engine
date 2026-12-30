import { describe, it, expect } from "vitest";
import {
  createGrouping,
  createGroup,
  addToGroup,
  removeFromGroup,
  ungroup,
  findGroup,
  isGrouped,
  getGroupMembers,
  getAllGroups,
  renameGroup,
  setGroupTransformTogether,
  applyGroupDelta,
} from "@/lib/studio/grouping-model";

describe("grouping-model", () => {
  describe("createGroup", () => {
    it("creates a group from members", () => {
      const { state, groupId } = createGroup(createGrouping(), ["e1", "e2"], { name: "Walls" });
      expect(groupId).toBe("grp-0");
      const g = state.groups[groupId];
      expect(g).toBeDefined();
      expect(g!.name).toBe("Walls");
      expect(g!.members).toEqual(["e1", "e2"]);
      expect(g!.transformTogether).toBe(true);
      expect(isGrouped(state, "e1")).toBe(true);
      expect(isGrouped(state, "e3")).toBe(false);
    });

    it("deduplicates members", () => {
      const { state } = createGroup(createGrouping(), ["e1", "e1", "e2", "e2"]);
      expect(getGroupMembers(state, Object.keys(state.groups)[0])).toEqual(["e1", "e2"]);
    });

    it("rejects empty members", () => {
      const { state, groupId } = createGroup(createGrouping(), []);
      expect(groupId).toBe("");
      expect(Object.keys(state.groups).length).toBe(0);
    });

    it("increments group id", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"]));
      ({ state: s } = createGroup(s, ["e2"]));
      expect(Object.keys(s.groups)).toEqual(["grp-0", "grp-1"]);
    });
  });

  describe("findGroup / isGrouped", () => {
    it("finds the group containing an entity", () => {
      const { state, groupId } = createGroup(createGrouping(), ["e1", "e2"]);
      expect(findGroup(state, "e1")?.id).toBe(groupId);
      expect(findGroup(state, "e99")).toBeNull();
    });
  });

  describe("addToGroup", () => {
    it("adds members to an existing group", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"]));
      s = addToGroup(s, "grp-0", ["e2", "e3"]);
      expect(getGroupMembers(s, "grp-0")).toEqual(["e1", "e2", "e3"]);
      expect(isGrouped(s, "e3")).toBe(true);
    });

    it("no-ops for unknown group", () => {
      const s = createGrouping();
      expect(addToGroup(s, "nope", ["e1"])).toBe(s);
    });

    it("no-ops when all members already present", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1", "e2"]));
      const before = s;
      s = addToGroup(s, "grp-0", ["e1", "e2"]);
      expect(s).toBe(before);
    });
  });

  describe("removeFromGroup", () => {
    it("removes members from a group", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1", "e2", "e3"]));
      s = removeFromGroup(s, ["e2"]);
      expect(getGroupMembers(s, "grp-0")).toEqual(["e1", "e3"]);
      expect(isGrouped(s, "e2")).toBe(false);
    });

    it("dissolves empty group", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"]));
      s = removeFromGroup(s, ["e1"]);
      expect(Object.keys(s.groups).length).toBe(0);
      expect(isGrouped(s, "e1")).toBe(false);
    });
  });

  describe("ungroup", () => {
    it("dissolves groups and ungroups members", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1", "e2"]));
      ({ state: s } = createGroup(s, ["e3"]));
      s = ungroup(s, ["grp-0"]);
      expect(Object.keys(s.groups).length).toBe(1); // grp-1 remains
      expect(isGrouped(s, "e1")).toBe(false);
      expect(isGrouped(s, "e2")).toBe(false);
      expect(isGrouped(s, "e3")).toBe(true);
    });
  });

  describe("renameGroup", () => {
    it("renames a group", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"], { name: "Old" }));
      s = renameGroup(s, "grp-0", "New");
      expect(stateGroupName(s, "grp-0")).toBe("New");
    });

    it("no-ops on same name", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"], { name: "Same" }));
      const before = s;
      s = renameGroup(s, "grp-0", "Same");
      expect(s).toBe(before);
    });
  });

  describe("setGroupTransformTogether", () => {
    it("toggles transformTogether", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"], { transformTogether: true }));
      s = setGroupTransformTogether(s, "grp-0", false);
      expect(stateGroupTransform(s, "grp-0")).toBe(false);
    });
  });

  describe("applyGroupDelta", () => {
    it("applies the same delta to every member", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1", "e2"], { transformTogether: true }));
      const out = applyGroupDelta(s, "grp-0", { position: [1, 2, 3] });
      expect(out.members).toEqual(["e1", "e2"]);
      expect(out.transforms["e1"]).toEqual({ position: [1, 2, 3] });
      expect(out.transforms["e2"]).toEqual({ position: [1, 2, 3] });
    });

    it("returns empty for non-grouped or transformTogether=false", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"], { transformTogether: false }));
      const out = applyGroupDelta(s, "grp-0", { position: [1, 2, 3] });
      expect(out.members).toEqual([]);
      expect(Object.keys(out.transforms).length).toBe(0);
    });
  });

  describe("getAllGroups", () => {
    it("returns all groups", () => {
      let s = createGrouping();
      ({ state: s } = createGroup(s, ["e1"], { name: "A" }));
      ({ state: s } = createGroup(s, ["e2"], { name: "B" }));
      expect(getAllGroups(s).map((g) => g.name).sort()).toEqual(["A", "B"]);
    });
  });
});

function stateGroupName(s: ReturnType<typeof createGrouping>, gid: string): string {
  return s.groups[gid]!.name;
}
function stateGroupTransform(s: ReturnType<typeof createGrouping>, gid: string): boolean {
  return s.groups[gid]!.transformTogether;
}
