[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
$exe = Join-Path $root 'build\llama-vulkan\bin\Release\llama-server.exe'

$serverExists = Test-Path -LiteralPath $exe
$modelExists = Test-Path -LiteralPath (Join-Path $root 'models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf')
$mmprojExists = Test-Path -LiteralPath (Join-Path $root 'models\nex\mmproj-Nex-N2.5-mini-Q8_0.gguf')
$configExists = Test-Path -LiteralPath (Join-Path $root 'opencode.json')
Write-Host '=== C:\aimx local model agent check ==='
Write-Host ('llama-server: {0}' -f $serverExists)
if ($serverExists) { & $exe --version; & $exe --list-devices }
Write-Host ('model: {0}' -f $modelExists)
Write-Host ('vision projector: {0}' -f $mmprojExists)
Write-Host ('OpenCode config: {0}' -f $configExists)
try {
    $h = Invoke-WebRequest -Uri 'http://127.0.0.1:8082/health' -UseBasicParsing -TimeoutSec 2
    Write-Host ('memory gateway 8082: HTTP {0}' -f $h.StatusCode)
} catch {
    Write-Host 'memory gateway 8082: not running (optional)'
}
