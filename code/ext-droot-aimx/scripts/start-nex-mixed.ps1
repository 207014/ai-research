[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)] [string]$ModelPath,
    # Keep the model's full 262144-token ceiling. KV is Q4 and only a bounded
    # expert slice is host-resident, so the default still fits under 8 GiB on
    # the RX 6800 XT. Use -NoKvOffload when host RAM is preferred for KV.
    [int]$Context = 262144,
    [ValidateSet('mmap','ram')][string]$StorageMode = 'ram',
    # -1 = all MoE experts on CPU (legacy eco mode), 0 = all on GPU,
    # >0 = only the first N transformer layers' experts on CPU.
    [int]$CpuMoeLayers = 20,
    # Eight host threads cover the RAM-resident MoE slice without saturating
    # the 13600K; the dense path remains on Vulkan.
    [int]$Threads = 8,
    [int]$ThreadsBatch = 8,
    # Larger prefill batches materially reduce time-to-first-token on Vulkan.
    # Use -Batch 64 -UBatch 16 for the legacy low-memory experiment.
    [int]$Batch = 2048,
    [int]$UBatch = 512,
    [int]$CacheRam = 8192,
    [switch]$NoKvOffload,
    # Prefix warming is opt-in.  It intentionally runs a real prefill and can
    # keep the GPU/CPU busy for a long time on a large DSH prompt.
    [switch]$PrefixWarmup
)

$ErrorActionPreference = 'Stop'
$root = 'C:\aimx'
$exe = Join-Path $root 'build\llama-vulkan\bin\Release\llama-server.exe'
$log = Join-Path $root ("logs\nex-mixed-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))

if (-not (Test-Path -LiteralPath $exe)) { throw "找不到 llama-server：$exe" }
if (-not (Test-Path -LiteralPath $ModelPath)) { throw "找不到模型：$ModelPath" }

$loadMode = if ($StorageMode -eq 'ram') { 'none' } else { 'mmap' }
$lazyMode = if ($StorageMode -eq 'ram') { 'off' } else { 'on' }

$args = @(
    '-m', (Resolve-Path -LiteralPath $ModelPath).Path,
    '--device', 'Vulkan0',
    '--load-mode', $loadMode,
    '--lazy-mode', $lazyMode,
    '--host', '127.0.0.1',
    '--port', '8083',
    '--api-key', 'local',
    '-c', [string]$Context,
    '-np', '1',
    '-ngl', '99',
    '-fa', 'on',
    '-ctk', 'q4_0',
    '-ctv', 'q4_0',
    '-b', [string]$Batch,
    '-ub', [string]$UBatch,
    '--fit', 'off',
    '--cache-prompt',
    '--cache-reuse', '256',
    '--cache-ram', [string]$CacheRam,
    '--kv-unified',
    '--cache-idle-slots',
    '--alias', 'nex-n2.5-mini',
    '--jinja',
    '--reasoning', 'auto'
)

# A 262K logical window is kept in host RAM so the GPU working set stays
# bounded.  At 64K the quantized KV cache can remain on the GPU for speed.
if ($NoKvOffload) {
    $args += '--no-kv-offload'
}

if ($CpuMoeLayers -lt 0) {
    $args += '--cpu-moe'
} elseif ($CpuMoeLayers -gt 0) {
    $args += @('--n-cpu-moe', [string]$CpuMoeLayers)
}

if ($Threads -gt 0) {
    $args += @('--threads', [string]$Threads)
}
if ($ThreadsBatch -gt 0) {
    $args += @('--threads-batch', [string]$ThreadsBatch)
} elseif ($Threads -gt 0) {
    $args += @('--threads-batch', [string]$Threads)
}

if ($CpuMoeLayers -lt 0) {
    $moeDescription = '全部 MoE 专家走 CPU/RAM（eco）'
} elseif ($CpuMoeLayers -eq 0) {
    $moeDescription = '全部 MoE 专家走 GPU（speed）'
} else {
    $moeDescription = ("前 {0} 层 MoE 专家走 CPU/RAM，其余走 GPU（balanced）" -f $CpuMoeLayers)
}
if ($ThreadsBatch -gt 0) { $effectiveThreadsBatch = $ThreadsBatch } elseif ($Threads -gt 0) { $effectiveThreadsBatch = $Threads } else { $effectiveThreadsBatch = 'default' }
Write-Host '启动 GPU + CPU/RAM 分层推理。'
Write-Host ("说明：{0}；StorageMode={1}（load-mode={2}, lazy-mode={3}）；threads={4}; threads-batch={5}" -f $moeDescription, $StorageMode, $loadMode, $lazyMode, $Threads, $effectiveThreadsBatch)

if ($PrefixWarmup) {
    $warm = Join-Path $root 'runtime\warm_nex_prefix.py'
    $prefix = Join-Path $root 'runtime\dsh-prefix.json'
    if ((Test-Path -LiteralPath $warm) -and (Test-Path -LiteralPath $prefix)) {
        $python = (Get-Command python -ErrorAction SilentlyContinue).Source
        if ($python) {
            Start-Process -FilePath $python -ArgumentList $warm -WindowStyle Hidden
            Write-Host '已在后台预热最近一次 DSH 系统/工具前缀。'
        }
    }
}
$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $exe @args 2>&1 | Tee-Object -FilePath $log
} finally {
    $ErrorActionPreference = $previousErrorActionPreference
}
