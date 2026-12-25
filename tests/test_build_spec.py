"""The build spec's contract (sections 0A-0B) must not name files, tests or cards that do not exist."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = (ROOT / "docs/BUILD_SPEC.md").read_text(encoding="utf-8")
CONTRACT = SPEC[SPEC.index("## 0A."):SPEC.index("## 1. ")]
ROWS = [[c.strip() for c in line.strip("|").split("|")] for line in CONTRACT.splitlines() if re.match(r"\| R\d\d ", line)]
STATES = {"MISSING", "FOUNDATION", "PARTIAL", "EXPERIMENTAL", "IMPLEMENTED", "VERIFIED", "BLOCKED"}


def test_every_path_in_the_contract_exists():
    paths = {p for p in re.findall(r"`([\w./-]+)`", CONTRACT) if "/" in p and not p.startswith("/")}
    paths.discard("integration/product")  # a branch
    assert len(paths) > 40
    assert sorted(p for p in paths if not (ROOT / p).exists()) == []


def test_requirement_rows_are_honest():
    assert [r[0] for r in ROWS] == [f"R{i:02d}" for i in range(1, len(ROWS) + 1)] and len(ROWS) > 20
    cards = set(re.findall(r"^### ([A-Z]{2}\d\d) ", SPEC, re.M))
    for rid, _promise, _code, state, proof, left in ROWS:
        assert state in STATES, rid
        assert ("test" in proof or "spec.ts" in proof) or state == "MISSING", f"{rid} claims {state} without proof"
        named = set(re.findall(r"\b[A-Z]{2}\d\d\b", left))
        assert named <= cards, f"{rid} names unknown cards {named - cards}"
        assert named or state in {"IMPLEMENTED", "VERIFIED", "EXPERIMENTAL"}, f"{rid} is unfinished but no card finishes it"
