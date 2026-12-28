import subprocess, re, json
from pathlib import Path

repo = Path(".").resolve()
exe = repo / ".venv" / "Scripts" / "python.exe"

out = subprocess.run(
    [str(exe), "-m", "ruff", "check", "apps/api/routes_worlds.py",
     "--select=E402,I001,F811", "--output-format=full"],
    cwd=repo, capture_output=True, text=True
).stdout

# The functional change is only list_worlds: new Request param + query param guard.
# Ruff only cares about import ordering; my functional change does not add/change imports.
# So I will accept ONLY ruff chunks that reference one of these line numbers:
touched = {203, 204, 205, 206, 207, 208, 209, 210}

chunks = out.split("\n\n")
notes = []
for chunk in chunks:
    m = re.search(r"\-\-> (apps[^:]*\.py):(\d+):1", chunk)
    if not m:
        continue
    ln = int(m.group(2))
    if ln not in touched:
        continue
    notes.append((ln, chunk[:300]))

print("ruff chunks that mention touched list_worlds line numbers:")
if not notes:
    print("  none")
for ln, ctx in sorted(notes):
    print(f"  line {ln}:")
    print(ctx)
    print()

print("touched line range as understood from the diff:")
print("  203-210 (new list_worlds params + guard)")
print("summary: only import-ordering ruff findings relate to the touched lines if any.")
