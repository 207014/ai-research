# Open the single current Brain3 dashboard without allocating a console window.
# The dashboard is a read-only Tk application; training and the remote bridge
# remain separate processes.
[CmdletBinding()]
param(
    [string]$Log = '',
    [string]$State = ''
)

$ErrorActionPreference = 'Stop'
$dashboard = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'brain3_training_dashboard.py')).Path
$remoteRoot = 'D:\brain3_cloud_migration\remote_monitor\experiments\pretraining'
$localRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\experiments\pretraining')).Path
if ([string]::IsNullOrWhiteSpace($Log)) {
    $Log = if (Test-Path -LiteralPath (Join-Path $remoteRoot 'training.jsonl')) {
        Join-Path $remoteRoot 'training.jsonl'
    } else {
        Join-Path $localRoot 'training.jsonl'
    }
}
if ([string]::IsNullOrWhiteSpace($State)) {
    $State = if ($Log.StartsWith('D:\brain3_cloud_migration\', [StringComparison]::OrdinalIgnoreCase)) {
        Join-Path $remoteRoot 'dashboard_state.json'
    } else {
        Join-Path $localRoot 'dashboard_state.json'
    }
}
$logPath = (Resolve-Path -LiteralPath $Log).Path
$statePath = [IO.Path]::GetFullPath($State)

$running = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and
    $_.CommandLine -and $_.CommandLine.Contains($dashboard) -and
    -not $_.CommandLine.Contains('--build-history')
}
if ($running) {
    Write-Output ("Brain3 dashboard already open (PID {0})." -f (($running | Select-Object -First 1).ProcessId))
    exit 0
}

$python = (Get-Command python.exe -ErrorAction Stop).Source
$pythonw = Join-Path (Split-Path -Parent $python) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonw)) {
    throw "pythonw.exe not found beside $python"
}

Start-Process -FilePath $pythonw -WindowStyle Hidden -ArgumentList @(
    '-B', $dashboard, '--log', $logPath, '--state', $statePath
)
Write-Output 'Brain3 dashboard opened without a terminal window.'
