# The only public training entry for the current Brain3 model.
[CmdletBinding(PositionalBinding=$false)]
param(
    [ValidateSet('Status','Train','Retire','Expand','Recalibrate','Rebirth','Repair','Context','FullExposure','PromoteMemory','Unified','Teach')]
    [string]$Action='Status',
    [ValidateRange(0,2147483647)][int]$Updates=0,
    [ValidateRange(0,0.0003)][double]$LearningRate=0,
    [string]$GraduationEvidence='',
    [string]$MemoryStore='',
    [switch]$CreateMemoryStore,
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$TrainingArguments=@()
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:RAYON_NUM_THREADS='2'
$env:TOKENIZERS_PARALLELISM='false'
$pendingOnline=Join-Path $PSScriptRoot 'observations\local_teaching\live_runtime.pt.online_pending'
if ($Action -ne 'Teach' -and (Test-Path -LiteralPath $pendingOnline)) {
    throw 'A local teaching update has a pending checkpoint/snapshot marker; resolve it with -Action Teach before any course or evaluation action.'
}
if ($Action -eq 'Teach') {
    if ($Updates -ne 0 -or $LearningRate -gt 0 -or $GraduationEvidence -or $MemoryStore -or $CreateMemoryStore) {
        throw 'Teach accepts its options only through -TrainingArguments.'
    }
    if ($TrainingArguments.Count -eq 0) {
        throw 'Teach requires the local teaching arguments, e.g. --question, --feedback, --target and --update.'
    }
    # The public Teach entry owns one persistence lineage.  Alternate roots or
    # output/snapshot/memory paths would create a second local model history,
    # so reject them before Python starts loading Brain3.
    if ($TrainingArguments | Where-Object {
            $_ -match '^--(?:root|output|runtime-snapshot|memory-store)(?:=|$)' }) {
        throw 'Teach uses the canonical checkpoint, snapshot, output and memory paths; custom paths are rejected.'
    }
    # Local teaching is a scoped action of the one public training entry, not a
    # second entry point. The tool still owns the single F/checkpoint contract.
    $brainArgs=@('-u','-B','-m','tools.teach_dialogue') + $TrainingArguments
} elseif ($Action -eq 'Unified') {
    if ($Updates -le 0) { throw 'Unified requires an explicit positive -Updates budget.' }
    if ($LearningRate -gt 0 -or $GraduationEvidence -or $MemoryStore -or $CreateMemoryStore) {
        throw 'Unified accepts course options only through -TrainingArguments; use --lr there.'
    }
    if ($TrainingArguments | Where-Object { $_ -match '^--(?:updates|max-updates)(?:=|$)' }) {
        throw 'Set the unified update budget only with -Updates.'
    }
    # Pass the complete course contract through to its one trainer. Keep the
    # explicit positive budget last, so argparse abbreviations cannot replace it.
    $brainArgs=@('-u','-B','-m','brain3.pretraining','train-reasoning') +
        $TrainingArguments + @('--updates',$Updates.ToString([System.Globalization.CultureInfo]::InvariantCulture))
} else {
    if ($TrainingArguments.Count -gt 0) { throw 'TrainingArguments applies only to Unified.' }
    $brainAction = if ($Action -eq 'FullExposure') { 'full-exposure' } elseif ($Action -eq 'PromoteMemory') { 'promote-memory' } else { $Action.ToLowerInvariant() }
    $brainArgs=@('-u','-B','-m','brain3.pretraining',$brainAction,'--max-updates',$Updates)
    if ($LearningRate -gt 0) {
        if ($Action -ne 'Train') { throw 'LearningRate applies only to Train.' }
        $brainArgs+=@('--lr',$LearningRate.ToString('G',[System.Globalization.CultureInfo]::InvariantCulture))
    }
    if ($Action -eq 'PromoteMemory') {
        if (-not $GraduationEvidence -or -not $MemoryStore) {
            throw 'PromoteMemory requires -GraduationEvidence and -MemoryStore.'
        }
        $brainArgs+=@('--graduation-evidence',$GraduationEvidence,'--memory-store',$MemoryStore)
        if ($CreateMemoryStore) { $brainArgs+='--create-memory-store' }
    }
}
python -B -m brain3.architecture_guard --check
if ($LASTEXITCODE -ne 0) { throw 'Source and authoritative design documents are not synchronized.' }
python @brainArgs
if ($LASTEXITCODE -ne 0) { throw 'Brain3 training entry failed.' }
