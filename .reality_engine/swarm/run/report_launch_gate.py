from pathlib import Path
import subprocess, json, sys

root = Path('/c/Users/shres/OneDrive/Desktop/codes/reality-engine')
subdir = root / '.reality_engine' / 'swarm' / 'run'
import os
os.environ['ROOT'] = str(root)

report = None
with open(subdir / 'report_launch_gate.sh', 'r') as _sh:
    try:
        p = subprocess.run(['bash', str(subdir / 'report_launch_gate.sh')],
                            cwd=str(root), capture_output=True, text=True, timeout=30)
        report = p.stdout
    except Exception as e:
        report = f'ERROR running shell: {e}\n'

lines = (report or '').split('\n')
out = []
for line in lines:
    if line.strip():
        out.append(line)
print('\n'.join(out))
