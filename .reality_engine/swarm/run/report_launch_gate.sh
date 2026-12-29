#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="/c/Users/shres/OneDrive/Desktop/codes/reality-engine"
cd "$REPO_ROOT"

echo "=== launch gate report ==="
echo "pwd: $(pwd)"
echo "whoami: $(whoami)"

if [ -f "$HOME/.reality_engine/gpu.lock" ]; then
  echo "gpu.lock is present"
  ls -la "$HOME/.reality_engine/gpu.lock"
  echo "creation time:"
  stat -c '%y' "$HOME/.reality_engine/gpu.lock" 2>/dev/null || stat -f '%Sm' "$HOME/.reality_engine/gpu.lock" 2>/dev/null || true
else
  echo "gpu.lock is absent"
fi

echo "branch: $(git branch --show-current)"
echo "HEAD: $(git rev-parse HEAD)"
echo "last commit: $(git log -1 --pretty=%h\ %s)"
echo "2bbf0424 is ancestor of HEAD: $(if git merge-base --is-ancestor 2bbf0424 HEAD; then echo YES; else echo NO; fi)"
echo "1b291b61 is ancestor of HEAD: $(if git merge-base --is-ancestor 1b291b61 HEAD; then echo YES; else echo NO; fi)"
echo "merge base of 2bbf0424 and 1b291b61: $(git merge-base 2bbf0424 1b291b61)"
echo "dirty status:"
git status --short

echo "=== launch reminders ==="
echo "Do not touch apps/api/jobs.py on this branch."
echo "Do not touch www on this branch."
echo "Do not take GPU work while gpu.lock is held."
