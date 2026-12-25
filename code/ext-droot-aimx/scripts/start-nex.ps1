[CmdletBinding()]
param(
    # The model metadata supports 262144. 65536 is the responsive DSH
    # profile; pass -Context 131072/262144 for long jobs or 32768 for low
    # memory.
    [int]$Context = 65536,
    [switch]$NoLog
)

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
$exe = Join-Path $root 'build\llama-vulkan\bin\Release\llama-server.exe'
$model = Join-Path $root 'models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf'
$log = Join-Path $root ("logs\nex-text-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))

if (-not (Test-Path -LiteralPath $exe)) { throw "找不到 llama-server：$exe" }
if (-not (Test-Path -LiteralPath $model)) { throw "找不到模型：$model；模型下载完成后再运行本脚本。" }
if ($Context -lt 2048) { throw 'Context 不建议低于 2048。' }

$args = @(
    '-m', $model,
    '--device', 'Vulkan0',
    '--host', '127.0.0.1',
    '--port', '8083',
    '--api-key', 'local',
    '-c', [string]$Context,
    '-np', '1',
    '-ngl', '99',
    '-fa', 'on',
    '-ctk', 'q4_0',
    '-ctv', 'q4_0',
    '-b', '1024',
    '-ub', '256',
    '--fit', 'off',
    '--cache-prompt',
    '--cache-reuse', '256',
    '--cache-ram', '8192',
    '--load-mode', 'none',
    '--lazy-mode', 'off',
    '--alias', 'nex-n2.5-mini',
    '--jinja',
    '--reasoning', 'auto'
)

Write-Host "启动 Nex-N2.5-mini 文本服务。"
Write-Host "模型：$model"
Write-Host "设备：Vulkan0 / RX 6800 XT"
Write-Host "上下文：$Context；API：http://127.0.0.1:8083/v1"

# llama-server 将运行日志写到 stderr；PowerShell 5/7 在 Stop 模式下会把
# 正常日志当成 NativeCommandError，导致服务刚启动就被脚本中断。调用期间
# 临时允许原生 stderr 继续流过，文件检查和参数校验仍保持 Stop 语义。
$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    if ($NoLog) {
        & $exe @args
    } else {
        & $exe @args 2>&1 | Tee-Object -FilePath $log
    }
} finally {
    $ErrorActionPreference = $previousErrorActionPreference
}
