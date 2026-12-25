# dump多prompt l_last轨迹(batch泛化):long3多样prompt+long2 held-out,供整前向batch编译
import os, subprocess, sys
D=sys.argv[1] if len(sys.argv)>1 else r"C:\权重研究\reverse_35b\traj_long3"
prompt=sys.argv[2] if len(sys.argv)>2 else ("中国的首都是北京。法国的首都是巴黎。日本的首都是东京。德国的首都是柏林。意大利的首都是罗马。"
        "熊猫吃竹子。老虎吃肉。兔子吃草。牛吃草。猫吃鱼。狗啃骨头。"
        "沙子做玻璃。木材做纸。铁矿炼钢。棉花织布。葡萄酿酒。"
        "天空是蓝色。草地是绿色。火焰是红色。雪花是白色。泥土是棕色。"
        "一年有四季。一周有七天。一天有二十四小时。三角形有三条边。正方形有四条边。")
os.makedirs(D,exist_ok=True)
mf=os.path.join(D,"manifest.jsonl")
if os.path.exists(mf): os.remove(mf)
env=dict(os.environ,LLAMA_DUMP_DIR=D)
exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
filters=["l_last","hc_mixed","model.input_embed"]
args=[exe,"-m",model,"-p",prompt,"-ngl","99","-c","512","-n","0"]
for f in filters: args+=["--tensor-filter",f]
print("traj dump:",len(prompt),"字 →",D,flush=True)
r=subprocess.run(args,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace")
print("rc",r.returncode,flush=True)
if os.path.exists(mf):
    import json
    lines=[json.loads(l) for l in open(mf,encoding="utf-8")]
    ll=[e for e in lines if e["name"].startswith("l_last-")]
    print(f"l_last层{len(ll)}",flush=True)