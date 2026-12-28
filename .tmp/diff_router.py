import subprocess, sys

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout

lines = diff.splitlines()
print("diff lines:", len(lines))
for i, line in enumerate(lines):
    if "router" in line.lower() or "worlds_shares" in line.lower() or "worlds_options" in line.lower() or "worlds_commands" in line.lower() or "worlds_refine" in line.lower() or "RE-ARCH" in line.lower():
        start = max(0,i-16)
        end = min(len(lines),i+16)
        print("--- match at diff line", i, "---")
        print("\n".join(lines[start:end]))
        sys.exit(0)
print("no router-related diff match found")
