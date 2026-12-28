import subprocess, sys

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424^..2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout
lines = diff.splitlines()
print("diff lines:", len(lines))
start = None
end = None
for i, line in enumerate(lines):
    if "modular routers" in line.lower() and line.startswith("-"):
        start = max(0, i-10)
    if start is not None and line.startswith("+") and "include_router" in line:
        if end is None:
            end = i+6
        break
if start is None or end is None:
    print("block not found")
    sys.exit(0)
print(f"Tail block from diff lines {start} to {end}:")
print("\n".join(lines[start:end]))
