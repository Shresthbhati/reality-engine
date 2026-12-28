#!/usr/bin/env bash
set -euo pipefail
repo_root="/c/Users/shres/OneDrive/Desktop/codes/reality-engine"
exe="$repo_root/.venv/Scripts/python.exe"
"$exe" - << 'PY'
import subprocess, re, json
from pathlib import Path

repo = Path("/c/Users/shres/OneDrive/Desktop/codes/reality-engine").resolve()
exe = repo / ".venv" / "Scripts" / "python.exe"

# Find the modular-router block in the committed file
f = repo / "apps" / "api" / "routes_worlds.py"
lines = f.read_text().splitlines()
start = None
end = None
for i, line in enumerate(lines):
    if "# Modular routers for shares" in line:
        start = i+1
    if start and "worlds.include_router(refine_router)" in line:
        end = i+1
        break
print("modular router block lines (1-based):", start, end)
block = lines[start-1:end]
print("block line count:", len(block))
print("--- block content ---")
import sys
for n, line in enumerate(block, start):
    print(f"{n:5d}: {line}")
PY
