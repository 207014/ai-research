[CmdletBinding()]
param([int]$Context = 4096)

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
$exe = Join-Path $root 'build\llama-vulkan\bin\Release\llama-server.exe'
$model = Join-Path $root 'models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf'
$mmproj = Join-Path $root 'models\nex\mmproj-Nex-N2.5-mini-Q8_0.gguf'
$log = Join-Path $root ("logs\nex-vision-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))

if (-not (Test-Path -LiteralPath $exe)) { throw "找不到 llama-server：$exe" }
if (-not (Test-Path -LiteralPath $model)) { throw "找不到模型：$model" }
if (-not (Test-Path -LiteralPath $mmproj)) { throw "找不到视觉投影：$mmproj；先下载 mmproj-Nex-N2.5-mini-Q8_0.gguf。" }

$args = @(
    '-m', $model,
    '--mmproj', $mmproj,
    '--mmproj-device', 'none',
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
    '-b', '128',
    '-ub', '32',
    '--fit', 'off',
    '--image-min-tokens', '512',
    '--image-max-tokens', '1024',
    '--alias', 'nex-n2.5-mini-vision',
    '--jinja',
    '--reasoning', 'auto'
)

Write-Host "启动 Nex-N2.5-mini 视觉服务，mmproj 留在 CPU。"
Write-Host "API：http://127.0.0.1:8083/v1"
$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $exe @args 2>&1 | Tee-Object -FilePath $log
} finally {
    $ErrorActionPreference = $previousErrorActionPreference
}
