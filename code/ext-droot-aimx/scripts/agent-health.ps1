[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
$exe = Join-Path $root 'build\llama-vulkan\bin\Release\llama-server.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "找不到 llama-server：$exe" }
$running = Get-CimInstance Win32_Process -Filter "Name = 'llama-server.exe'" | Where-Object { $_.ExecutablePath -eq $exe }
if ($running) {
    Write-Host 'C:\aimx 的 llama-server 已经在运行。'
    $running | Select-Object ProcessId,CommandLine
    $pidList = @($running | ForEach-Object { $_.ProcessId })
    try {
        $samples = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop |
            Select-Object -ExpandProperty CounterSamples |
            Where-Object { $name = $_.InstanceName; $pidList | ForEach-Object { $name -like ("pid_{0}_*" -f $_) } }
        if ($samples) {
            $gb = ($samples | Measure-Object -Property CookedValue -Sum).Sum / 1GB
            Write-Host ('llama-server 专用显存约：{0:N2} GB' -f $gb)
        }
    } catch {
        Write-Host '专用显存计数器不可用（不影响服务）。'
    }
} else {
    Write-Host '没有发现 C:\aimx 的 llama-server 进程。'
}
try {
    $h = Invoke-WebRequest -Uri 'http://127.0.0.1:8083/health' -UseBasicParsing -TimeoutSec 3
    Write-Host "HTTP 8083 health: $($h.StatusCode)"
} catch {
    Write-Host 'HTTP 8083 health: 未连接'
}
try {
    $g = Invoke-WebRequest -Uri 'http://127.0.0.1:8082/health' -UseBasicParsing -TimeoutSec 2
    Write-Host "HTTP 8082 memory gateway: $($g.StatusCode)"
} catch {
    Write-Host 'HTTP 8082 memory gateway: 未启动（可选）'
}
