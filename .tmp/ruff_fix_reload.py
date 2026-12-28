from pathlib import Path
import subprocess, sys

repo = Path(".").resolve()
exe = repo / ".venv" / "Scripts" / "python.exe"

before = repo / "apps" / "api" / "routes_worlds.py"
before_block_start = None
before_block_end = None
for i, line in enumerate(before.read_text().splitlines()):
    if "# Modular routers for shares" in line:
        before_block_start = i+1
    if before_block_start and "worlds.include_router(refine_router)" in line:
        before_block_end = i+1
        break
print("before block lines:", before_block_start, before_block_end)

rc = subprocess.run([str(exe), "-m", "ruff", "check", str(before),
                    "--select=E402,I001,F811", "--fix"],
                   cwd=repo, capture_output=True, text=True)
print("ruff --fix rc:", rc.returncode)
print("ruff stdout tail:", rc.stdout[-400:])
print("ruff stderr tail:", rc.stderr[-400:])

after = repo / "apps" / "api" / "routes_worlds.py"
after_block_start = None
after_block_end = None
for i, line in enumerate(after.read_text().splitlines()):
    if "# Modular routers for shares" in line:
        after_block_start = i+1
    if after_block_start and "worlds.include_router(refine_router)" in line:
        after_block_end = i+1
        break
print("after block lines:", after_block_start, after_block_end)

if before_block_start == after_block_start and before_block_end == after_block_end:
    print("BLOCK PRESERVED: same span")
    block = after.read_text().splitlines()[before_block_start-1:before_block_end]
    for n, line in enumerate(block, before_block_start):
        print(f"{n:5d}: {line}")
else:
    print("BLOCK MOVED OR CHANGED")
    print("before:", before_block_start, before_block_end)
    print("after:", after_block_start, after_block_end)
    print("--- after block lines ---")
    block = after.read_text().splitlines()[after_block_start-1:after_block_end]
    for n, line in enumerate(block, after_block_start):
        print(f"{n:5d}: {line}")
