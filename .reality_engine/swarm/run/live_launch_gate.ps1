$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\shres\OneDrive\Desktop\codes\reality-engine'
Set-Location $repo

function sh([scriptblock]$cmd) { & $cmd 2>&1 }
function set_boolean([scriptblock]$test, [string]$label) {
    $v = & $test
    if ($v) { Write-Host "${label}: True" }
    else    { Write-Host "${label}: False" }
}

Write-Host '=== live launch gate (PS1) ==='
Write-Host 'pwd:' (Split-Path -Leaf (Get-Location).Path)
Write-Host 'whoami:' (whoami)

$lk = "$env:USERPROFILE\.reality_engine\gpu.lock"
if (Test-Path $lk) {
    Write-Host 'gpu.lock present:'
    Get-Item $lk | Select-Object FullName, Length, LastWriteTime
} else {
    Write-Host 'no gpu.lock'
}

Write-Host 'branch:' (sh { git branch --show-current })
Write-Host 'HEAD:' (sh { git rev-parse HEAD })
Write-Host 'last commit:' (sh { git log -1 --pretty=format:'%h %s' })
set_boolean { git merge-base --is-ancestor 2bbf0424 HEAD } '2bbf0424 is ancestor of HEAD'
set_boolean { git merge-base --is-ancestor 1b291b61 HEAD } '1b291b61 is ancestor of HEAD'
Write-Host 'merge base of 2bbf0424 and 1b291b61:' (sh { git merge-base 2bbf0424 1b291b61 })
Write-Host 'dirty status:'
sh { git status --short }

Write-Host '=== launch reminders ==='
Write-Host 'Do not touch apps/api/jobs.py on this branch.'
Write-Host 'Do not touch www on this branch.'
Write-Host 'Do not take GPU work while gpu.lock is held.'
