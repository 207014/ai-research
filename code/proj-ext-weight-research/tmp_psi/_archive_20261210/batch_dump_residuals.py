import os, subprocess, time
DUMP=r"C:\权重研究\reverse_35b\activations_diverse"; os.makedirs(DUMP,exist_ok=True)
env=dict(os.environ, LLAMA_DUMP_DIR=DUMP)
exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
prompts=[
 "中国的首都是北京。法国的首都是巴黎。日本的首都是东京。",
 "猫吃鱼。鸟吃虫。牛吃草。马吃草。",
 "因为下雨所以带伞。因为天冷所以穿衣。",
 "先打开文件然后读取内容。先学习再实践最后总结。",
 "太阳从东方升起。月亮在夜晚出现。星星闪烁。",
 "医生治病。老师教书。农民种田。工人做工。",
 "春天花开。夏天炎热。秋天凉爽。冬天雪落。",
 "学习需要思考。思考需要知识。知识需要积累。",
]
filters=["l_last","ffn_moe_swiglu","ffn_moe_down","ffn_moe_topk","ffn_moe_weights"]
t0=time.time()
for i,p in enumerate(prompts):
    di=os.path.join(DUMP,f"p{i}"); os.makedirs(di,exist_ok=True)
    envi=dict(os.environ, LLAMA_DUMP_DIR=di)
    args=[exe,"-m",model,"-p",p,"-ngl","99","-c","512"]
    for f in filters: args+=["--tensor-filter",f]
    r=subprocess.run(args,env=envi,capture_output=True,text=True,encoding="utf-8",errors="replace")
    print(f"[{i+1}/{len(prompts)}] {p[:20]}... rc{r.returncode} {round(time.time()-t0)}s",flush=True)
print(f"DONE {len(prompts)} prompts {round(time.time()-t0)}s",flush=True)