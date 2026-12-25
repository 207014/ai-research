# Wholesale完整程序提取（混合加速）：numpy SVD + GPU lens矩阵乘
import sys, os, json, time, functools
import numpy as np, torch, torch_directml
DEV=torch_directml.device()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; OUT=r"C:\权重研究\reverse_35b"
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name=="tokenizer.ggml.tokens":
        rt=[bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
@functools.lru_cache(maxsize=None)
def _b2u():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
U2B={v:k for k,v in _b2u().items()}
def dec(s):
    try: return bytes(U2B[c] for c in s).decode("utf-8","replace")
    except KeyError: return s
vocab=[dec(s) for s in rt]
E=np.load(f"{W}/token_embd_weight.npy").astype(np.float32)
O=np.load(f"{W}/output_weight.npy").astype(np.float32)
En=torch.from_numpy(E/np.linalg.norm(E,axis=1,keepdims=True).clip(1e-8)).to(DEV)
On=torch.from_numpy(O/np.linalg.norm(O,axis=1,keepdims=True).clip(1e-8)).to(DEV)
del E,O
def topk_gpu(cos,k=6):
    idx=torch.topk(cos,k,dim=0).indices.cpu().numpy()
    return [[vocab[int(idx[t,j])] for t in range(k)] for j in range(cos.shape[1])]

program={}; t0=time.time()
for L in range(40):
    down=torch.from_numpy(np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy").astype(np.float32)).to(DEV)  # (256,2048,512)
    gate=torch.from_numpy(np.load(f"{W}/blk_{L}_ffn_gate_exps_weight.npy").astype(np.float32)).to(DEV)  # (256,512,2048)
    # GPU批量Gram
    Gw=(down.transpose(1,2)@down).cpu().numpy()   # (256,512,512)
    Gr=(gate@gate.transpose(1,2)).cpu().numpy()
    evw,ecw=np.linalg.eigh(Gw)                     # 批量eigh
    evr,ecr=np.linalg.eigh(Gr)
    V2=ecw[:,:,-2:][:,:,::-1]; Sw=np.sqrt(evw[:,-2:][:,::-1].clip(1e-9))   # (256,512,2),(256,2)
    Ug2=ecr[:,:,-2:][:,:,::-1]; Sr=np.sqrt(evr[:,-2:][:,::-1].clip(1e-9))
    V2t=torch.from_numpy(np.ascontiguousarray(V2)).to(DEV)
    Ug2t=torch.from_numpy(np.ascontiguousarray(Ug2)).to(DEV)
    Swt=torch.from_numpy(np.ascontiguousarray(Sw)).to(DEV)
    Srt=torch.from_numpy(np.ascontiguousarray(Sr)).to(DEV)
    Wdir=(down@V2t)/Swt[:,None,:]                  # (256,2048,2) 写
    Rdir=(gate.transpose(1,2)@Ug2t)/Srt[:,None,:]  # (256,2048,2) 读
    Wd=Wdir.permute(1,0,2).reshape(2048,512)
    Rd=Rdir.permute(1,0,2).reshape(2048,512)
    wtop=topk_gpu(On@Wd); rtop=topk_gpu(En@Rd)
    svs=Sw[:,0].tolist()
    del down,gate,Wdir,Rdir,Wd,Rd
    program[L]={e:{"write":wtop[e*2],"write2":wtop[e*2+1],"read":rtop[e*2],"sv":round(svs[e],1)} for e in range(256)}
    json.dump(program,open(f"{OUT}/complete_program.json","w",encoding="utf-8"),ensure_ascii=False)
    print(L,"done",round(time.time()-t0),"s",flush=True)
print("DONE",round(time.time()-t0),"s",flush=True)