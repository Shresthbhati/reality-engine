import subprocess, sys

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424^..2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout
lines = diff.splitlines()
print("diff lines:", len(lines))

# Find the last '+' that contains "include_router(refine_router)"
last = None
for i, line in enumerate(lines):
    if line.startswith("+") and "include_router(refine_router)" in line:
        last = i
if last is None:
    print("no '+' include_router(refine_router) found")
    sys.exit(0)

start = max(0, last-24)
end = min(len(lines), last+8)
print(f"Tail context around last '+' include_router(refine_router) (diff line {last}):")
print("\n".join(lines[start:end]))
