$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\shres\OneDrive\Desktop\codes\reality-engine'

function safe-sh([string]$cmd) {
    $out = & $cmd 2>&1
    $out -join [Environment]::NewLine
}

Write-Host '=== launch gate report ==='
Write-Host 'pwd:' (Split-Path -Leaf (Get-Location).Path)
Write-Host 'whoami:' (whoami)

if (Test-Path "$env:USERPROFILE\.reality_engine\gpu.lock") {
    Write-Host 'gpu.lock is present'
    Get-Item "$env:USERPROFILE\.reality_engine\gpu.lock" | Select-Object FullName, Length, LastWriteTime
} else {
    Write-Host 'gpu.lock is absent'
}

Write-Host 'branch:' (safe-sh { git branch --show-current })
Write-Host 'HEAD:' (safe-sh { git rev-parse HEAD })
Write-Host 'last commit:' (safe-sh { git log -1 --pretty=format:'%h %s' })
Write-Host '2bbf0424 is ancestor of HEAD:' ([bool](safe-sh { git merge-base --is-ancestor 2bbf0424 HEAD }))
Write-Host '1b291b61 is ancestor of HEAD:' ([bool](safe-sh { git merge-base --is-ancestor 1b291b61 HEAD }))
Write-Host 'merge base of 2bbf0424 and 1b291b61:' (safe-sh { git merge-base 2bbf0424 1b291b61 })
Write-Host 'dirty status:'
safe-sh { git status --short }

Write-Host '=== launch reminders ==='
Write-Host 'Do not touch apps/api/jobs.py on this branch.'
Write-Host 'Do not touch www on this branch.'
Write-Host 'Do not take GPU work while gpu.lock is held.'
