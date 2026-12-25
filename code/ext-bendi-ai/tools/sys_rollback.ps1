# 回滚 Y-1/Y-3：恢复用户原来自定义电源计划，移除我加的两条 Defender 排除（用户原有的原样保留）。
$log = "$env:TEMP\sys_rollback.log"
"== rollback start " + (Get-Date) | Out-File $log -Encoding utf8
# 1. 只删我加的两条
try {
  Remove-MpPreference -ExclusionPath 'C:\aimodels'
  Remove-MpPreference -ExclusionPath 'C:\bendiAI\build'
  'defender-revert: ok' | Out-File $log -Append -Encoding utf8
} catch { 'defender-revert: FAIL ' + $_.Exception.Message | Out-File $log -Append -Encoding utf8 }
# 2. 电源计划回到用户自定义
try {
  powercfg /setactive 09c772e7-1bc3-4389-9748-1d05c0e27381
  'power-revert: ok' | Out-File $log -Append -Encoding utf8
} catch { 'power-revert: FAIL ' + $_.Exception.Message | Out-File $log -Append -Encoding utf8 }
# 3. 读回验证
try { 'exclusions-now: ' + ((Get-MpPreference).ExclusionPath -join '; ') | Out-File $log -Append -Encoding utf8 } catch { 'exclusions: unreadable' | Out-File $log -Append -Encoding utf8 }
try { ('active-now: ' + ((powercfg /getactivescheme) -join ' ')) | Out-File $log -Append -Encoding utf8 } catch { 'active: unreadable' | Out-File $log -Append -Encoding utf8 }
"== rollback end" | Out-File $log -Append -Encoding utf8