$ErrorActionPreference = "Stop"
$ws = "C:\Users\<user>\Documents\deepseek-harness\default-workspace"
$full = [System.IO.File]::ReadAllText("$ws\cni_p003_full_prompt.md", [System.Text.Encoding]::UTF8)
$model = "D:\bendiAI\Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf"

$CR = [char]13
$LF = [char]10

function Esc($s) {
  $r = $s.Replace("\", "\\")
  $r = $r.Replace("`"", "\"")
  $r = $r.Replace($CR + $LF, "\n")
  $r = $r.Replace($LF, "\n")
  $r = $r.Replace($CR, "\r")
  $r = $r.Replace("`t", "\t")
  return $r
}
$mEsc = Esc $model
$cEsc = Esc $full
$json = "{" + [char]34 + "model" + [char]34 + ":" + [char]34 + $mEsc + [char]34 + "," + [char]34 + "messages" + [char]34 + ":[" + [char]34 + "object" + [char]34 + ":" + [char]34 + "role" + [char]34 + "," + [char]34 + "user" + [char]34 + "}," + [char]34 + "content" + [char]34 + ":" + [char]34 + $cEsc + [char]34 + "}]," + [char]34 + "max_tokens" + [char]34 + ":4000," + [char]34 + "temperature" + [char]34 + ":0.4," + [char]34 + "top_p" + [char]34 + ":0.9}"
$bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
[System.IO.File]::WriteAllBytes("$ws\cni_p003_request.json", $bytes)
"  JSON payload = " + $json.Length + " 字节 / prompt " + $full.Length + " 字符"

$sw = [Diagnostics.Stopwatch]::StartNew()
try {
  $r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/chat/completions" -Method Post -Body $bytes -ContentType "application/json; charset=utf-8" -TimeoutSec 1800
  $sw.Stop()
  $out = $r.choices[0].message.content
  $dir = "$ws\cni_p003_output"
  if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
  $fp = $dir + "\P0-03-EventStore合同-本地模型产出.md"
  [System.IO.File]::WriteAllText($fp, $out, [System.Text.UTF8Encoding]::new($false))
  "  prompt_tokens = " + $r.usage.prompt_tokens
  "  completion   = " + $r.usage.completion_tokens
  "  耗时 " + [math]::Round($sw.Elapsed.TotalSeconds,1) + " s   速度 " + [math]::Round($r.usage.completion_tokens/$sw.Elapsed.TotalSeconds,2) + " t/s"
  "  输出 " + $out.Length + " 字符 -> " + $fp
} catch {
  "  失败: " + $_.Exception.Message
}