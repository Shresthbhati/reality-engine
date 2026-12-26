import sys
import time
sys.path.insert(0, '.')

start = time.time()
import pytest
import subprocess

# Run a single test with timeout
result = subprocess.run(
    [sys.executable, '-m', 'pytest', 
     'tests/integration/test_export_acceptance.py::TestGltfExport::test_gltf_export_produces_valid_artifact',
     '-xvs'],
    cwd='C:\\Users\\shres\\.cline\\worktrees\\308f4\\reality-engine',
    capture_output=True, text=True, timeout=180
)

elapsed = time.time() - start
print("STDOUT:", result.stdout[:3000] if result.stdout else "(empty)")
print("STDERR:", result.stderr[:3000] if result.stderr else "(empty)")
print(f"Exit code: {result.returncode}")
print(f"Elapsed: {elapsed:.1f}s")