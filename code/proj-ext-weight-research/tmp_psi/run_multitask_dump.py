import os, subprocess
exe = r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
base = r"D:\权重研究_dump\activations_rerun_20261210\multitask"  # 旧数据在D归档;重跑独立目录(16935)
tasks = {
    "fact":      "中国的首都是",
    "math":      "3加4等于",
    "reason":    "鸟会飞麻雀是鸟所以麻雀会",
    "dialogue":  "你好吗我",
    "code":      "def add(a,b): return a",
    "translate": "apple的中文是",
}
filters = ["l_last","ffn_out","result_output","ffn_moe_topk","ffn_moe_weights_norm",
           "ffn_moe_swiglu","ffn_moe_down","ffn_moe_out","attn_output","ple_gate",
           "beta_sigmoid","a_softplus","linear_attn_out","hc_gate"]
for name, prompt in tasks.items():
    dump = os.path.join(base, name); os.makedirs(dump, exist_ok=True)
    mf = os.path.join(dump, "manifest.jsonl")
    if os.path.exists(mf): os.remove(mf)
    env = dict(os.environ, LLAMA_DUMP_DIR=dump)
    args = [exe,"-m",model,"-p",prompt,"-ngl","99","-c","512"]
    for f in filters: args += ["--tensor-filter", f]
    print(f"=== {name}: {prompt} ===", flush=True)
    r = subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if os.path.exists(mf):
        n = len(open(mf,encoding='utf-8').read().strip().split('\n'))
        print(f"  dumped {n} tensors, rc={r.returncode}", flush=True)
    else:
        print(f"  FAIL rc={r.returncode}: {r.stderr[-300:]}", flush=True)
print("ALL DONE", flush=True)