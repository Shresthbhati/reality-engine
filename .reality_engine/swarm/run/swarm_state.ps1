$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\shres\OneDrive\Desktop\codes\reality-engine'
Write-Host '=== swarm state snapshot helper ==='
Write-Host 'pwd:' (Split-Path -Leaf (Get-Location).Path)
Write-Host 'whoami:' (whoami)
if (Test-Path "$env:USERPROFILE\.reality_engine\gpu.lock") {
    Write-Host 'gpu.lock held, creation time:'
    Get-Item "$env:USERPROFILE\.reality_engine\gpu.lock" | Select-Object FullName, Length, LastWriteTime
} else {
    Write-Host 'no gpu.lock'
}
Write-Host 'branch:' (git branch --show-current)
Write-Host 'HEAD:' (git rev-parse HEAD)
Write-Host 'last commit:' (git log -1 --pretty=format:'%h %s')
Write-Host 'ancestry 2bbf0424:' ([bool](git merge-base --is-ancestor 2bbf0424 HEAD))
Write-Host 'ancestry 1b291b61:' ([bool](git merge-base --is-ancestor 1b291b61 HEAD))
Write-Host 'merge base:' (git merge-base 2bbf0424 1b291b61)
Write-Host 'dirty:' (git status --short)
Write-Host '=== launch decision note ==='
Write-Host 'Do not touch apps/api/jobs.py on this branch.'
Write-Host 'Do not touch www on this branch.'
Write-Host 'Do not take GPU work while gpu.lock is held.'
