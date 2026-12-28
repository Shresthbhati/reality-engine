import subprocess, sys, re

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424^..2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout
lines = diff.splitlines()
print("diff lines:", len(lines))

# Show the region from deleted vertical_slice-like block up through the new modular routers block.
# Find the first '-' line in the tail that contains 'shared_walls' or 'completeness_meta'
start = None
for i, line in enumerate(lines):
    if line.startswith("-") and ("shared_walls" in line or "completeness_meta" in line):
        start = i
        break

if start is None:
    print("no tail block start found")
    sys.exit(0)

# End at the last '+' include_router(refine_router) line
end = None
for i, line in enumerate(lines):
    if line.startswith("+") and "include_router(refine_router)" in line:
        end = i+1
if end is None:
    print("no tail block end found")
    sys.exit(0)

print(f"Tail block from diff line {start} to {end}:")
tail = lines[start:end]
print("tail line count:", len(tail))
print("--- tail block content ---")
for n, line in enumerate(tail, start):
    print(f"{n:5d}: {line}")
