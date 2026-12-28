import subprocess, json
from pathlib import Path

repo = Path(".").resolve()
exe = repo / ".venv" / "Scripts" / "python.exe"

branch = subprocess.run(["git","branch","--show-current"], cwd=repo, capture_output=True, text=True).stdout.strip()
head  = subprocess.run(["git","rev-parse","HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
head1 = subprocess.run(["git","log","-1","--oneline"], cwd=repo, capture_output=True, text=True).stdout.strip()
status = subprocess.run(["git","status","--short"], cwd=repo, capture_output=True, text=True).stdout.strip()

from pathlib import Path
f = repo / "apps" / "api" / "routes_worlds.py"
lines = f.read_text().splitlines()

def find_block(lines):
    s = e = None
    for i, line in enumerate(lines):
        if "# Modular routers for shares" in line:
            s = i+1
        if s and "worlds.include_router(refine_router)" in line:
            e = i+1
            break
    return s, e

rs, re_ = find_block(lines)
block_present = rs is not None and re_ is not None
block_text = None
if block_present:
    block_text = "\n".join(lines[rs-1:re_])

ruff_rc = subprocess.run([str(exe),"-m","ruff","check","apps/api/routes_worlds.py","--select=E402,I001,F811"], cwd=repo, capture_output=True, text=True).returncode
ruff_full_errors = subprocess.run([str(exe),"-m","ruff","check","apps/api/routes_worlds.py","--select=E402,I001,F811","--output-format=full"], cwd=repo, capture_output=True, text=True).stdout.count("\nE403") + subprocess.run([str(exe),"-m","ruff","check","apps/api/routes_worlds.py","--select=E402,I001,F811"], cwd=repo, capture_output=True, text=True).stdout.count("\nE403")

tests_passed = subprocess.run([str(exe),"-m","pytest","tests/test_build_spec.py","-q","--tb=line"], cwd=repo, capture_output=True, text=True).stdout + subprocess.run([str(exe),"-m","pytest","tests/test_build_spec.py","-q","--tb=line"], cwd=repo, capture_output=True, text=True).stderr
tests_exit = subprocess.run([str(exe),"-m","pytest","tests/test_build_spec.py","-q","--tb=line"], cwd=repo, capture_output=True).returncode

data = {
  "branch": branch,
  "head_sha": head,
  "head_one_line": head1,
  "status_short": status,
  "file_lines": len(lines),
  "modular_router_start": rs,
  "modular_router_end": re_,
  "modular_router_present": block_present,
  "modular_router_text_len": len(block_text) if block_text else None,
  "ruff_select_rc": ruff_rc,
  "ruff_E403_count": ruff_full_errors,
  "tests_exit": tests_exit,
  "tests_output_tail": (subprocess.run([str(exe),"-m","pytest","tests/test_build_spec.py","-q","--tb=line"], cwd=repo, capture_output=True, text=True).stdout + subprocess.run([str(exe),"-m","pytest","tests/test_build_spec.py","-q","--tb=line"], cwd=repo, capture_output=True, text=True).stderr)[-300:],
}
print(json.dumps(data, indent=2))
Path(".tmp/current_state.json").write_text(json.dumps(data, indent=2))
print("wrote .tmp/current_state.json")
