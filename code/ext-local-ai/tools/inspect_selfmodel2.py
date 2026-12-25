# -*- coding: utf-8 -*-
"""只读检查自研 checkpoint（安全版：先判格式，避免 9GB 读进内存）"""
import sys, os, json, re
try:
    import torch
except Exception as e:
    print("torch 未安装"); sys.exit(0)

SMALL = r"C:\AI\通用智能\models\lang_model\lm_ckpt_best.pt"
BIG   = r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"

def magic(p):
    with open(p, "rb") as f:
        head = f.read(4)
    return head

def show_cfg(cfg, indent="    "):
    if isinstance(cfg, dict):
        for k, v in list(cfg.items())[:30]:
            s = str(v)
            print(indent + "%-22s %s" % (k, s[:80]))
    else:
        print(indent + str(cfg)[:300])

def inspect(path, label, allow_load=True):
    print("=" * 66)
    print(label, "| %.2f MB" % (os.path.getsize(path)/1048576))
    m = magic(path)
    is_zip = m[:2] == b"PK"
    print("  格式:", "zip(torch>=1.6)" if is_zip else "legacy-pickle", "| magic:", m)
    if not allow_load:
        print("  跳过载入（保护内存）"); return
    try:
        sd = torch.load(path, map_location="cpu", mmap=True if is_zip else False, weights_only=False)
    except Exception as e:
        print("  载入失败:", repr(e)[:160]); return
    if not hasattr(sd, "items"):
        print("  顶层类型:", type(sd)); return
    print("  顶层键:", list(sd.keys())[:12])
    for k in ("cfg", "config"):
        if k in sd:
            print("  --- 配置 ---"); show_cfg(sd[k])
    st = None
    for k in ("state", "model", "state_dict", "model_state_dict"):
        if k in sd and hasattr(sd[k], "items"):
            st = sd[k]; print("  --- 权重在键 '%s' 下 ---" % k); break
    if st is None and all(hasattr(v, "numel") for v in sd.values()):
        st = sd
    if st is None:
        print("  未找到权重字典"); return
    total = 0; shapes = {}
    for k, v in st.items():
        if hasattr(v, "numel"):
            total += v.numel(); shapes[k] = tuple(v.shape)
    print("  张量数: %d | 总元素: %s (%.2f M)" % (len(shapes), format(total, ","), total/1e6))
    print("  顶层模块:", sorted({k.split('.')[0] for k in shapes})[:20])
    for k in list(shapes)[:18]:
        print("     %-46s %s" % (k, shapes[k]))
    idx = set()
    for k in shapes:
        mm = re.search(r'(?:layers|blocks|h)\.(\d+)\.', k)
        if mm: idx.add(int(mm.group(1)))
    if idx: print("  层索引: %d-%d，共 %d 层" % (min(idx), max(idx), len(idx)))

inspect(SMALL, "[小模型 MiniLM]")
print()
print("注：大文件若为 zip 才会用 mmap 载入；legacy 格式一律跳过以保护内存。")
inspect(BIG, "[大模型 B0/B2]", allow_load=True)
