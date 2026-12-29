Swarm launch helper files for A1.

Files here are launch/audit helpers, not deliverable swarm output.

Run on Windows from the repo root:

powershell -NoProfile -ExecutionPolicy Bypass -File .reality_engine/swarm/run/swarm_launch_checklist.ps1

On Git Bash / WSL / Unix shells:

.reality_engine/swarm/run/swarm_launch_checklist.sh

Both report the same launch gate info: current identity, gpu.lock state, ancestry, and working-tree state.
