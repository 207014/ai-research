[CmdletBinding()]
param(
    [ValidateSet('auto','full','mmap','ram')][string]$Mode = 'auto',
    # 64K is the responsive DSH profile. Use -Context 131072 or 262144 for
    # long jobs, or 32768 when VRAM is especially tight.
    [int]$Context = 65536,
    [string]$ModelPath = 'C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf'
)

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
$serverExe = Join-Path $root 'build\llama-vulkan\bin\Release\llama-server.exe'
if (-not (Test-Path -LiteralPath $serverExe)) { throw "找不到 llama-server：$serverExe" }
if (Get-Process llama-server -ErrorAction SilentlyContinue) {
    throw '已有 llama-server 在运行。先停止旧服务，再启动自动档。'
}

if ($Mode -eq 'auto') {
    # 借鉴成品 resources.yaml 的“空闲用满、被占用则降级”原则：
    # 只看专用显存计数，不猜游戏进程，也不改系统电源策略。
    $usedGb = 0.0
    try {
        $samples = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop |
            Select-Object -ExpandProperty CounterSamples
        if ($samples) { $usedGb = (($samples | Measure-Object -Property CookedValue -Sum).Sum / 1GB) }
    } catch {
        $usedGb = 0.0
    }
    # RX 6800 XT 16GB：其他程序占用约 4GB 以上时，保守走 CPU-MoE。
    $Mode = if ($usedGb -ge 4.0) { 'mmap' } else { 'full' }
    Write-Host ("自动档：检测到其他 GPU 专用显存约 {0:N2}GB，选择 {1}。" -f $usedGb, $Mode)
}

switch ($Mode) {
    'full' {
        & (Join-Path $root 'scripts\start-nex.ps1') -Context $Context
    }
    'mmap' {
        & (Join-Path $root 'scripts\start-nex-mixed.ps1') -ModelPath $ModelPath -Context $Context -StorageMode mmap
    }
    'ram' {
        & (Join-Path $root 'scripts\start-nex-mixed.ps1') -ModelPath $ModelPath -Context $Context -StorageMode ram
    }
}
