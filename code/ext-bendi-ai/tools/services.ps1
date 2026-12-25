# bendiAI services control (ASCII only)
# 2026-10: gateway/llama retired. This script now runs the memory watcher.
param([ValidateSet("start","stop","status")][string]$Action = "status")
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\<user>\AppData\Local\Programs\Python\Python310\python.exe'
$ingest = 'C:\bendiAI\tools\memory_ingest.py'
$pyArgs = 'C:\bendiAI\tools\memory_ingest.py --watch --interval 120 --minutes 720 --session-cwd'

function Watcher-Running {
  $found = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*memory_ingest.py*" }
  return [bool]$found
}

if ($Action -eq "status") {
  Write-Output ("memory watcher : " + (Watcher-Running))
  Write-Output "18081 llama : retired"
  Write-Output "18082 gateway : retired"
  exit 0
}

if ($Action -eq "stop") {
  Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*memory_ingest.py*" } | ForEach-Object {
    try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop; Write-Output ("stopped watcher pid " + $_.ProcessId) } catch { }
  }
  Start-Sleep -Seconds 1
  Write-Output ("after stop: watcher=" + (Watcher-Running))
  exit 0
}

if (Watcher-Running) { Write-Output "SKIP watcher (already running)" } else {
  $r = ([wmiclass]"Win32_Process").Create($py + " " + $pyArgs)
  Write-Output ("STARTED watcher pid=" + $r.ProcessId)
}
Start-Sleep -Seconds 3
Write-Output ("watcher ready: " + (Watcher-Running))
