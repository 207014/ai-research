# -*- coding: utf-8 -*-
import os, sys
os.environ["OMP_NUM_THREADS"]="2"
import torch, torch_directml
torch.set_num_threads(2)
sys.path.insert(0, r"D:\研究\life")
DEV = torch_directml.device()
print("dev", DEV, flush=True)
# empty cat
a = torch.zeros(0,2,256, device=DEV)
b = torch.randn(16,2,256, device=DEV)
try:
    c = torch.cat([a,b],0)
    print("cat empty+nonempty OK", c.shape, flush=True)
except Exception as e:
    print("cat empty FAIL:", repr(e)[:200], flush=True)
# nonempty cat
try:
    c = torch.cat([b,b],0)
    print("cat nonempty OK", c.shape, flush=True)
except Exception as e:
    print("cat nonempty FAIL:", repr(e)[:200], flush=True)
# cat with detached
try:
    c = torch.cat([b.detach(), b],0)
    print("cat detach OK", c.shape, flush=True)
except Exception as e:
    print("cat detach FAIL:", repr(e)[:200], flush=True)
# rope-like slicing then cat
x = torch.randn(16,16,256, device=DEV)
try:
    y = torch.cat([x[...,:32], x[...,32:64], x[...,64:]], -1)
    print("rope cat OK", y.shape, flush=True)
except Exception as e:
    print("rope cat FAIL:", repr(e)[:200], flush=True)
# stack list (attn outs)
try:
    outs=[torch.randn(16,256,device=DEV) for _ in range(16)]
    y=torch.stack(outs,1)
    print("stack OK", y.shape, flush=True)
except Exception as e:
    print("stack FAIL:", repr(e)[:200], flush=True)