# dump 35B注意力激活(L3首注意力层):Qcur/Kcur/Vcur/attn_output,长序列+held-out,供激活匹配编译life SWA
import os, subprocess, sys
D=r"D:\权重研究_dump\activations_rerun_20261210\attn_long"  # 旧数据在D归档;重跑独立目录(16935)
os.makedirs(D,exist_ok=True)
mf=os.path.join(D,"manifest.jsonl")
if os.path.exists(mf): os.remove(mf)
env=dict(os.environ,LLAMA_DUMP_DIR=D)
exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
prompt=sys.argv[1] if len(sys.argv)>1 else ("中国的首都是北京。法国的首都是巴黎。日本的首都是东京。德国的首都是柏林。意大利的首都是罗马。"
        "熊猫吃竹子。老虎吃肉。兔子吃草。牛吃草。猫吃鱼。狗啃骨头。"
        "沙子做玻璃。木材做纸。铁矿炼钢。棉花织布。葡萄酿酒。"
        "天空是蓝色。草地是绿色。火焰是红色。雪花是白色。泥土是棕色。"
        "一年有四季。一周有七天。一天有二十四小时。三角形有三条边。正方形有四条边。")
filters=["Qcur","Kcur","Vcur","Qcur_normed","Kcur_normed","attn_output","attn_pregate","gate_sigmoid","hc_mixed","l_last","Qcur_full"]
args=[exe,"-m",model,"-p",prompt,"-ngl","99","-c","512","-n","0"]
for f in filters: args+=["--tensor-filter",f]
print("attn dump:",len(prompt),"字",flush=True)
r=subprocess.run(args,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace")
print("rc",r.returncode,flush=True)
if os.path.exists(mf):
    lines=open(mf,encoding="utf-8").read().strip().split("\n")
    print(f"dumped {len(lines)} tensors",flush=True)
    import json
    for ln in lines:
        e=json.loads(ln)
        if e["name"].endswith("-3") and ("Qcur" in e["name"] or "Kcur" in e["name"] or "Vcur" in e["name"] or "attn_output" in e["name"]):
            print("  ",e["name"],e["ne"],flush=True)