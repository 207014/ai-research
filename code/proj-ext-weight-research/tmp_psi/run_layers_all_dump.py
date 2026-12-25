"""采全部40层的四流残差,用于测每层对最终输出的边际贡献。
只采 l_last(8192维/层/ token);2000 token 足够,不必长。"""
import os
import subprocess
from pathlib import Path

DUMP = Path(r"D:\权重研究_dump\activations_rerun_20261210\activations_layers_all")  # 旧数据在D归档;重跑独立目录(16935)
EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SOURCES = [
    (Path(r"C:\权重研究\psi_lang_principles.md"), 2500),
    (Path(r"C:\aimodels\llama.cpp\src\models\qwen4exp.cpp"), 1500),
    (Path(r"C:\权重研究\35b_general_language_analysis.md"), 1200),
]

prompt = "\n\n".join(path.read_text(encoding="utf-8", errors="replace")[:limit] for path, limit in SOURCES)
print(f"prompt chars {len(prompt)}", flush=True)

DUMP.mkdir(parents=True, exist_ok=True)
manifest = DUMP / "manifest.jsonl"
if manifest.exists():
    manifest.unlink()
args = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99", "-c", "4096", "-b", "4096", "-n", "0"]
for layer in range(40):
    args += ["--tensor-filter", f"l_last-{layer}$"]
result = subprocess.run(args, env=dict(os.environ, LLAMA_DUMP_DIR=str(DUMP)),
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
print("returncode", result.returncode, flush=True)
for line in result.stdout.splitlines():
    if "number of input tokens" in line:
        print(line.strip(), flush=True)
print("stderr tail:", result.stderr[-800:], flush=True)
print("manifest lines", sum(1 for _ in manifest.open(encoding="utf-8")) if manifest.exists() else 0, flush=True)
