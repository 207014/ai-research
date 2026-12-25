# 长序列GDN dump:抓全序列predelta q/k/v+累积state(非3token零态),逆向真实主语存储检索律
import os, subprocess, sys
DUMP = r"D:\权重研究_dump\activations_rerun_20261210\activations_long"  # 旧数据在D归档;重跑独立目录(16935)
os.makedirs(DUMP, exist_ok=True)
mf = os.path.join(DUMP, "manifest.jsonl")
if os.path.exists(mf): os.remove(mf)
env = dict(os.environ, LLAMA_DUMP_DIR=DUMP)
exe = r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
prompt = sys.argv[1] if len(sys.argv) > 1 else "中国的首都是北京。法国的首都是巴黎。日本的首都是东京。德国的首都是柏林。请问中国的首都是哪里？"
filters = ["state_predelta", "q_conv_predelta", "k_conv_predelta", "v_conv_predelta",
           "beta_sigmoid", "a_softplus", "gate", "conv_output_silu", "z",
           "final_output", "linear_attn_out", "l_last", "hc_mixed", "ffn_out",
           "model.input_embed", "ffn_moe_topk", "ffn_moe_weights"]
args = [exe, "-m", model, "-p", prompt, "-ngl", "99", "-c", "512", "-n", "0"]
for f in filters:
    args += ["--tensor-filter", f]
print("RUN long dump:", prompt, flush=True)
r = subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
print("STDOUT tail:\n", r.stdout[-1500:], flush=True)
print("STDERR tail:\n", r.stderr[-1200:], flush=True)
print("returncode", r.returncode, flush=True)
if os.path.exists(mf):
    lines = open(mf, encoding="utf-8").read().strip().split("\n")
    print(f"dumped {len(lines)} tensors -> {DUMP}", flush=True)
    for ln in lines[:40]: print("  ", ln, flush=True)