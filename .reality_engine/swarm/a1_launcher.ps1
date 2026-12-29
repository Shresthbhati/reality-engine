$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\shres\OneDrive\Desktop\codes\reality-engine'
Set-Location $repo
Write-Host '=== Launch helper: active identity on this machine ==='
Write-Host 'pwd:'
Split-Path -Leaf (Get-Location).Path
Write-Host 'whoami:'
whoami
if (Test-Path "$env:USERPROFILE\.reality_engine\gpu.lock") {
    Write-Host 'locked-by owner (if gpu.lock is held):'
    Get-Item "$env:USERPROFILE\.reality_engine\gpu.lock" | Select-Object FullName, Length, LastWriteTime
} else {
    Write-Host 'no gpu.lock'
}
Write-Host '=== current git identity ==='
git branch --show-current
git rev-parse HEAD
git log -1 --pretty=format:'%h %s'
Write-Host '=== working tree ==='
git status --short
Write-Host '=== launch decision note ==='
Write-Host 'I should not touch apps/api/jobs.py on this branch.'
Write-Host 'I should not touch www on this branch.'
Write-Host 'I should not take GPU work while gpu.lock is held.'
