[CmdletBinding()]
param(
    [switch]$MemoryGateway,
    [Parameter(ValueFromRemainingArguments=$true)] [string[]]$Prompt
)

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
Set-Location -LiteralPath $root

try {
    Invoke-RestMethod -Uri 'http://127.0.0.1:8083/health' -TimeoutSec 3 | Out-Null
} catch {
    throw '本地模型服务尚未启动。先运行 scripts\start-nex.ps1 或 scripts\start-nex-mixed.ps1，再运行本脚本。'
}

$model = if ($MemoryGateway) { 'local-memory/nex-n2.5-mini' } else { 'local/nex-n2.5-mini' }
if ($MemoryGateway) {
    try {
        Invoke-RestMethod -Uri 'http://127.0.0.1:8082/health' -TimeoutSec 3 | Out-Null
    } catch {
        throw '记忆网关尚未启动。先运行 scripts\start-nex-memory-gateway.ps1，或省略 -MemoryGateway 使用直连。'
    }
}

if ($Prompt.Count -gt 0) {
    & opencode run --model $model ($Prompt -join ' ')
} else {
    & opencode --model $model
}
