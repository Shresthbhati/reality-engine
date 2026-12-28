import subprocess, sys, re

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424^..2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout
lines = diff.splitlines()
print("diff lines:", len(lines))

# Look for the last '-' lines of modular router block (the deleted version from before the commit)
start = None
end = None
for i, line in enumerate(lines):
    if line.startswith("-") and "Modular routers for shares" in line:
        if start is None:
            start = i
    if start is not None and line.startswith("-") and "worlds.include_router(refine_router)" in line:
        end = i+1
        break
if start is None or end is None:
    print("deleted modular router block not found")
    sys.exit(0)
print(f"Deleted modular router block from diff lines {start} to {end}:")
block = lines[start:end]
print("--- deleted block content ---")
for n, line in enumerate(block, start):
    print(f"{n:5d}: {line}")
