"""The master registry keeps its shape and never claims a status it has no record for."""

from engine.multiengine import master_registry as reg


def test_groups_and_stages_are_ordered_and_connected():
    assert [g["number"] for g in reg.GROUPS] == list(range(1, 25))
    for group in reg.GROUPS:
        assert len(group["engines"]) == len(set(group["engines"])), group["name"]
        assert all(group["steps"]) and all(group["engines"])
    assert len(reg.STAGES) == 27
    used = set()
    for index, (name, groups, after) in enumerate(reg.STAGES, 1):
        assert all(previous < index for previous in after), name  # so the assembly line has no cycle
        used |= set(groups)
    assert used == set(range(1, 25))


def test_status_comes_only_from_records():
    known = reg.statuses()
    assert set(known.values()) <= set(reg.ORDER)
    assert known["SAGA GIS"] == "listed"
    assert known["TripoSR"] not in ("listed", "registered")


def test_mermaid_names_every_stage():
    text = reg.mermaid()
    assert all(name in text for name, _, _ in reg.STAGES)
