"""一次转储回答无损判据:源各层可达流形的维数是否<=life的512维残差。
采 l_last(四流残差8192)、ffn_out、linear_attn_out(块输出2048),覆盖5个深度层。
只采唯一命名的张量,避免同层重复记录造成歧义。"""
import os
import subprocess
from pathlib import Path

DUMP = Path(r"D:\权重研究_dump\activations_rerun_20261210\activations_manifold_long")  # 旧数据在D归档;重跑独立目录(16935)
EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SOURCES = [
    (Path(r"C:\权重研究\psi_lang_principles.md"), 6000),
    (Path(r"C:\aimodels\llama.cpp\src\models\qwen4exp.cpp"), 3500),
    (Path(r"C:\权重研究\35b_general_language_analysis.md"), 3000),
    (Path(r"C:\权重研究\tools\psi_lang_compiler.py"), 2500),
]
LAYERS = (0, 9, 19, 29, 38)          # 38 而非 39：末层被源前向裁剪
NAMES = ("l_last", "ffn_out", "linear_attn_out")

prompt = "\n\n".join(path.read_text(encoding="utf-8", errors="replace")[:limit] for path, limit in SOURCES)
print(f"prompt chars {len(prompt)}", flush=True)

DUMP.mkdir(parents=True, exist_ok=True)
manifest = DUMP / "manifest.jsonl"
if manifest.exists():
    manifest.unlink()
args = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99", "-c", "8192", "-b", "8192", "-n", "0"]
for layer in LAYERS:
    for name in NAMES:
        args += ["--tensor-filter", f"{name}-{layer}$"]
result = subprocess.run(args, env=dict(os.environ, LLAMA_DUMP_DIR=str(DUMP)),
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
print("returncode", result.returncode, flush=True)
for line in result.stdout.splitlines():
    if "number of input tokens" in line:
        print(line.strip(), flush=True)
print("stderr tail:", result.stderr[-1200:], flush=True)
print("manifest lines", sum(1 for _ in manifest.open(encoding="utf-8")) if manifest.exists() else 0, flush=True)
