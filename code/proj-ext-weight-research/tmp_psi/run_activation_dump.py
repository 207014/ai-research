import os, subprocess, sys
DUMP = r"D:\权重研究_dump\activations_rerun_20261210\activations"  # 旧数据在D归档old_activations_archive;重跑独立目录(16935)
os.makedirs(DUMP, exist_ok=True)
# 清空旧manifest防追加混淆
mf = os.path.join(DUMP, "manifest.jsonl")
if os.path.exists(mf): os.remove(mf)
env = dict(os.environ, LLAMA_DUMP_DIR=DUMP)
exe = r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
prompt = sys.argv[1] if len(sys.argv) > 1 else "中国的首都是"
filters = ["l_last", "ffn_out", "result_norm", "result_output", "hc_mixed", "hc_norm",
           "linear_attn", "state_predelta", "beta_sigmoid", "a_softplus", "conv_output",
           "q_conv", "k_conv", "v_conv", "final_output",
           "Qcur", "Kcur", "Vcur", "attn_", "kqv", "kq_soft", "indexer_",
           "hc_gate", "hc_combine", "ple_", "ffn_shexp", "shared_expert",
           "ffn_moe_logits", "ffn_moe_probs", "ffn_moe_topk", "ffn_moe_weights", "ffn_moe_swiglu", "ffn_moe_down", "ffn_moe_out"]
args = [exe, "-m", model, "-p", prompt, "-ngl", "99", "-c", "512"]
for f in filters:
    args += ["--tensor-filter", f]
print("RUN:", " ".join(args), flush=True)
r = subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
print("STDOUT tail:\n", r.stdout[-3000:], flush=True)
print("STDERR tail:\n", r.stderr[-2000:], flush=True)
print("returncode", r.returncode, flush=True)
if os.path.exists(mf):
    lines = open(mf, encoding="utf-8").read().strip().split("\n")
    print(f"dumped {len(lines)} tensors -> {DUMP}", flush=True)