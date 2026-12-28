import subprocess, sys, re

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424^..2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout
lines = diff.splitlines()
print("diff lines:", len(lines))

# Show the modular-router block both sides around the match
for i, line in enumerate(lines):
    if "worlds_shares" in line and line.startswith("-"):
        start = max(0,i-24)
        end = min(len(lines),i+32)
        print("--- context around deleted modular-router block (diff line", i, ") ---")
        print("\n".join(lines[start:end]))
        sys.exit(0)
print("no deleted modular-router block found")
