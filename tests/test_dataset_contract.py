"""Dataset prerequisite contract (docs/engineering/TEST_DATASET_CONTRACT.md).

Every test that reads a real on-disk dataset ``datasets/<name>`` must declare
``@pytest.mark.requires("dataset:<name>")`` so the capability system can
skip (default CI) or fail (``RE_STRICT_REQUIREMENTS=1``) honestly when the
data is absent — never silently substitute synthetic data.

Not every ``datasets/X`` string in a source is a dataset dependency: some
are path strings constructed in-memory (e.g. ``datasets/indoor``), the
registry doc, or ``datasets/README.md`` (a file, not a directory). Only
entries that resolve to an actual on-disk dataset directory are enforced.

This module:

1. Discovers real dataset directories under ``datasets/``.
2. Maps each real dataset -> test files that reference it.
3. Cross-checks each mapping is covered by a ``requires`` marker.
4. Confirms each declared requirement references a real dataset.

Run::

    python -m pytest tests/test_dataset_contract.py -v --tb=line -q
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"
DATASETS_DIR = ROOT / "datasets"

_DATASET = re.compile(r"datasets[/\\]+([A-Za-z0-9_.-]+)")
#: find dataset:<name> declared anywhere (handles requires("colmap", "dataset:X") too)
_REQUIRES_DATASET = re.compile(r"dataset:([A-Za-z0-9_.-]+)")


def _test_files():
    return sorted(TESTS_DIR.rglob("test_*.py"))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _strip_docstrings_and_comments(text: str) -> str:
    """Strip docstrings and comments so only code references to datasets/
    are scanned, not explanatory text.

    Regular string literals (e.g. Path("datasets/X")) are kept; only
    docstrings (leading triple-quote blocks) and '#' comments go away.
    """
    # remove block docstrings: """...""" and '''...'''
    text = re.sub(r'"""[\s\S]*?"""', '', text)
    text = re.sub(r"'''[\s\S]*?'''", '', text)
    # remove line comments (but not inside strings — good enough for this scan)
    lines = []
    for line in text.split("\n"):
        # strip a trailing # comment that is not inside a string
        in_str = False
        quote = None
        cut = len(line)
        for i, ch in enumerate(line):
            if in_str:
                if ch == quote:
                    in_str = False
            elif ch in ('"', "'"):
                in_str = True
                quote = ch
            elif ch == "#":
                cut = i
                break
        lines.append(line[:cut])
    return "\n".join(lines)


def _datasets_referenced(text: str) -> set[str]:
    return set(_DATASET.findall(_strip_docstrings_and_comments(text)))


def _datasets_required(text: str) -> set[str]:
    return set(_REQUIRES_DATASET.findall(text))


def _real_datasets() -> set[str]:
    """On-disk dataset directory names (excludes README.md and in-memory path strings)."""
    return {p.name for p in DATASETS_DIR.iterdir() if p.is_dir()}


def _dataset_refs_per_file():
    """{test rel path: set of real dataset names it references}."""
    real = _real_datasets()
    out: dict[str, set[str]] = {}
    for tf in _test_files():
        rel = tf.relative_to(ROOT).as_posix()
        refs = {ds for ds in _datasets_referenced(_read(tf)) if ds in real}
        if refs:
            out[rel] = refs
    return out


def _dataset_entries():
    """(real_dataset_name, [test files referencing it]) for every real dataset."""
    entries: dict[str, list[str]] = {}
    for rel, refs in _dataset_refs_per_file().items():
        for ds in refs:
            entries.setdefault(ds, []).append(rel)
    return sorted(entries.items())


# --------------------------------------------------------------------------- contract tests

@pytest.mark.parametrize("dataset,files", _dataset_entries())
def test_referenced_dataset_exists_on_disk(dataset, files):
    """Every dataset a test references is a real on-disk directory."""
    assert (DATASETS_DIR / dataset).is_dir(), (
        f"dataset {dataset!r} is referenced by {files} but "
        f"datasets/{dataset} does not exist"
    )


def test_every_dataset_reading_test_declares_requires():
    """Each test file that reads a real dataset must declare requires("dataset:<name>")."""
    problems: list[str] = []
    real = _real_datasets()
    for tf in _test_files():
        rel = tf.relative_to(ROOT).as_posix()
        text = _read(tf)
        referenced = {ds for ds in _datasets_referenced(text) if ds in real}
        required = {r for r in _datasets_required(text) if r in real}
        missing = sorted(referenced - required)
        if missing:
            problems.append(f"{rel}: reads {sorted(referenced)} but declares requires for {sorted(required)}")
    assert not problems, "dataset contract violations:\n" + "\n".join(problems)


def test_declared_dataset_requirements_all_reference_real_datasets():
    """No test may declare requires("dataset:...") for a non-existent dataset.

    This module itself is excluded: its docstrings quote the marker syntax.
    """
    problems: list[str] = []
    real = _real_datasets()
    for tf in _test_files():
        if tf.name in ("test_dataset_contract.py", "test_ci_tooling.py"):
            continue
        rel = tf.relative_to(ROOT).as_posix()
        text = _read(tf)
        required = {r for r in _datasets_required(text) if r not in real}
        if required:
            problems.append(f"{rel}: declares requires for {sorted(required)} which are not real datasets")
    assert not problems, "declared-but-nonexistent dataset requirements:\n" + "\n".join(problems)


def test_south_building_real_photo_dataset_is_referenced():
    """south_building (the only real-photo dataset) is referenced by the default suite."""
    referenced = set().union(*_dataset_refs_per_file().values()) if _dataset_refs_per_file() else set()
    assert "south_building" in referenced, "south_building (the real-photo dataset) must be referenced"
