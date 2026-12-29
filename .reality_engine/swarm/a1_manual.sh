#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "=== Reconcile active identity on this machine ==="
echo "pwd:"
pwd
echo "whoami:"
whoami
echo "locked-by owner (if gpu.lock is held):"
if [ -f "$HOME/.reality_engine/gpu.lock" ]; then
  ls -la "$HOME/.reality_engine/gpu.lock"
  echo "created:"
  stat -c '%y' "$HOME/.reality_engine/gpu.lock" 2>/dev/null || stat -f '%Sm' "$HOME/.reality_engine/gpu.lock" 2>/dev/null || true
else
  echo "no gpu.lock"
fi
echo "=== current git identity ==="
git branch --show-current
git rev-parse HEAD
git log -1 --pretty=format:'%h %s'
echo "=== working tree ==="
git status --short
echo "=== note ==="
echo "I should not touch apps/api/jobs.py on this branch."
echo "I should not touch www on this branch."
echo "I should not take GPU work while gpu.lock is held."
