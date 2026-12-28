import subprocess, sys, re

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424^..2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout
lines = diff.splitlines()
print("diff lines:", len(lines))

# Find last '+' modular router block in diff.
start = None
end = None
for i, line in enumerate(lines):
    if line.startswith("+") and "# Modular routers for shares" in line:
        start = i
    if start is not None and line.startswith("+") and "include_router(refine_router)" in line:
        end = i+1
        break
if start is None or end is None:
    print("new modular router block not found")
    sys.exit(0)

print(f"New modular router block from diff line {start} to {end}:")
tail = lines[start:end]
print("tail line count:", len(tail))
print("--- tail block content ---")
for n, line in enumerate(tail, start):
    print(f"{n:5d}: {line}")
