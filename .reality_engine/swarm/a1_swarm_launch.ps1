$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\shres\OneDrive\Desktop\codes\reality-engine'
Set-Location $repo

$step = {
  param([string]$label, [scriptblock]$action)
  Write-Host "=== $label ==="
  try {
    & $action
  } catch {
    Write-Host "FAILED: $_"
    throw
  }
}

$step 'pwd / whoami / lock' {
  Write-Host 'pwd:' (Split-Path -Leaf (Get-Location).Path)
  Write-Host 'whoami:' (whoami)
  if (Test-Path "$env:USERPROFILE\.reality_engine\gpu.lock") {
    Write-Host 'gpu.lock held:' (Get-Item "$env:USERPROFILE\.reality_engine\gpu.lock").LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')
  } else {
    Write-Host 'no gpu.lock'
  }
}

$step 'git identity' {
  Write-Host 'branch:' (git branch --show-current)
  Write-Host 'HEAD:' (git rev-parse HEAD)
  Write-Host 'last message:' (git log -1 --pretty=format:'%h %s')
  Write-Host 'ancestry (2bbf0424 is ancestor of HEAD):' (git merge-base --is-ancestor 2bbf0424 HEAD; if ($?) { 'YES' } else { 'NO' })
  Write-Host 'ancestry (1b291b61 is ancestor of HEAD):' (git merge-base --is-ancestor 1b291b61 HEAD; if ($?) { 'YES' } else { 'NO' })
}

$step 'working tree' {
  git status --short
}

$step 'launch gate' {
  Write-Host 'I should not touch apps/api/jobs.py on this branch.'
  Write-Host 'I should not touch www on this branch.'
  Write-Host 'I should not take GPU work while gpu.lock is held.'
}
