[CmdletBinding()]
param(
    [int]$Port = 8082,
    [int]$UpstreamPort = 8083,
    # Keep a bounded hot working set so long sessions do not slow down as
    # history grows. Full records stay on SSD and can be recalled; use
    # -TargetTokens 220000 for an explicit all-history run.
    [int]$TargetTokens = 60000,
    [int]$RecentMessages = 10,
    [int]$MemoryChars = 6000,
    [int]$MaxRecords = 100000
)

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
$python = (Get-Command python -ErrorAction Stop).Source
$gateway = Join-Path $root 'runtime\nex_memory_gateway.py'
if (-not (Test-Path -LiteralPath $gateway)) { throw "找不到网关：$gateway" }

Write-Host "启动 Nex SSD/RAM 记忆网关：http://127.0.0.1:$Port/v1"
Write-Host "上游模型：http://127.0.0.1:$UpstreamPort/v1；上下文目标：$TargetTokens tokens"
& $python $gateway --host 127.0.0.1 --port $Port --upstream "http://127.0.0.1:$UpstreamPort" `
    --db (Join-Path $root 'runtime\memory.sqlite3') --target-tokens $TargetTokens `
    --recent-messages $RecentMessages --memory-chars $MemoryChars --max-records $MaxRecords
