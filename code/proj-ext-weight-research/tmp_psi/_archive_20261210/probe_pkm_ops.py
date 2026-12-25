"""定位 PKM _kn 在 DirectML 上失败的算子。"""
import torch
import torch_directml

DEVICE = torch_directml.device()
for sub in (512, 1024):
    k = torch.randn(2, sub, 64, device=DEVICE)
    for name, fn in (("pow2", lambda t: t.pow(2)),
                     ("mean", lambda t: t.pow(2).mean(-1, keepdim=True)),
                     ("add_eps", lambda t: t.pow(2).mean(-1, keepdim=True) + 1e-6),
                     ("rsqrt", lambda t: torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)),
                     ("sqrt_div", lambda t: t / torch.sqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)),
                     ("kn_full", lambda t: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6))):
        try:
            out = fn(k)
            print(f"sub={sub} {name}: ok shape={tuple(out.shape)}", flush=True)
        except Exception as error:
            print(f"sub={sub} {name}: FAIL {type(error).__name__} {error}", flush=True)
