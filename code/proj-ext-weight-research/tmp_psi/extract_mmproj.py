# 提取mmproj真ViT权重到npy(多模态转移地基):ViT blocks+deepstack projector+patch embed
import sys, numpy as np, os
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
OUT=r"C:\权重研究\psi_compiler_real\qwen3vl_mmproj_tensors"
os.makedirs(OUT,exist_ok=True)
r=GGUFReader(r"D:\aimodels\Qwen3-VL-32B-mmproj\mmproj-Qwen3VL-32B-Instruct-F16.gguf")
cnt=0
for t in r.tensors:
    nm=t.name.replace(".","_")
    data=np.array(t.data)  # ggml tensor data
    # F16→float32
    if data.dtype==np.float16: data=data.astype(np.float32)
    np.save(f"{OUT}/{nm}.npy",data)
    cnt+=1
print(f"提取mmproj ViT权重 {cnt}张量 → {OUT}",flush=True)
# 关键projector形状
for key in ["v_deepstack_24_fc2_weight","v_deepstack_8_fc1_weight","v_blk_0_attn_qkv_weight"]:
    fs=f"{OUT}/{key}.npy"
    if os.path.exists(fs): print(key, np.load(fs).shape,flush=True)
import glob
patch=[f for f in glob.glob(f"{OUT}/*.npy") if "patch" in f.lower() or "embed" in f.lower() or "pos" in f.lower()]
print("patch/embed相关:",[f.split('/')[-1] for f in patch[:6]],flush=True)