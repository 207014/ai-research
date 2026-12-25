# -*- coding: utf-8 -*-
"""DML 张量序列化/优化器态恢复探针（Life.save/_load_full_state 路径预检）。"""
import os, sys, tempfile
os.environ["OMP_NUM_THREADS"] = "2"
import torch, torch_directml
torch.set_num_threads(2)
DEV = torch_directml.device()
tmp = tempfile.mkdtemp()

# 1) torch.save/load DML tensor
t = torch.randn(8, 8, device=DEV)
p = os.path.join(tmp, "t.pt")
try:
    torch.save({"x": t}, p, _use_new_zipfile_serialization=False)
    d = torch.load(p, weights_only=False)
    print("save/load DML tensor OK, loaded device:", d["x"].device, "equal:", bool(torch.equal(d["x"].cpu(), t.cpu())), flush=True)
except Exception as e:
    print("save/load DML FAIL:", repr(e)[:200], flush=True)
try:
    d2 = torch.load(p, weights_only=False, map_location="cpu")
    print("map_location=cpu OK:", d2["x"].device, flush=True)
except Exception as e:
    print("map_location cpu FAIL:", repr(e)[:200], flush=True)

# 2) AdamW state roundtrip on DML
try:
    p1 = torch.nn.Parameter(torch.randn(16, 16, device=DEV))
    opt = torch.optim.AdamW([p1], lr=2e-4, foreach=False)
    (p1.sum()).backward(); opt.step()
    sd = opt.state_dict()
    torch.save(sd, os.path.join(tmp, "opt.pt"), _use_new_zipfile_serialization=False)
    sd2 = torch.load(os.path.join(tmp, "opt.pt"), weights_only=False)
    p2 = torch.nn.Parameter(torch.randn(16, 16, device=DEV))
    opt2 = torch.optim.AdamW([p2], lr=2e-4, foreach=False)
    opt2.load_state_dict(sd2)
    print("AdamW state roundtrip OK; exp_avg dev:", opt2.state[p2]["exp_avg"].device, flush=True)
except Exception as e:
    print("AdamW roundtrip FAIL:", repr(e)[:250], flush=True)

# 3) cross-device copy_ (CPU ckpt -> DML param)
try:
    pd = torch.nn.Parameter(torch.zeros(4, 4, device=DEV))
    pd.copy_(torch.ones(4, 4))
    print("copy_ CPU->DML OK:", float(pd.sum()), flush=True)
except Exception as e:
    print("copy_ FAIL:", repr(e)[:200], flush=True)

# 4) torch.equal cross-device
try:
    r = torch.equal(torch.ones(4), torch.ones(4, device=DEV))
    print("torch.equal cross-device:", r, flush=True)
except Exception as e:
    print("torch.equal cross-device FAIL:", repr(e)[:150], flush=True)