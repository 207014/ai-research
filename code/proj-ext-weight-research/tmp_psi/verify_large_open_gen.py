# 开放生成：全词表 logits 贪心续写（不是 K 区 argmax）。CPU。
# 前缀各接 12 token；同时对照“裸 LifeModel+strict=False”错误加载的输出。
import sys, json, time
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tmp_psi")
import numpy as np
import torch
from verify_large_load_recall import load_model
from life.model.lib import TorchLibrary
from life.model.model import LifeModel

torch.set_num_threads(4)
PREFIXES = ["中国的首都是", "今天天气", "我们一起去", "你好"]


def gen(m, lv, text, n_new=12, device="cpu"):
    ids = lv.encode(text)
    lib = TorchLibrary(card_dim=512, dtype=torch.float32, device=device)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    out_ids = []
    cur = ids
    with torch.no_grad():
        for step in range(n_new):
            o = m(torch.tensor([cur], device=device), ctx, window=128)
            nxt = int(o["logits"][0, -1].argmax())
            out_ids.append(nxt)
            cur = [nxt]           # 状态接力，每次只喂新 token
    return out_ids, lv.decode(out_ids)


def main():
    t0 = time.time()
    m, cfg, lv, Pk, sd = load_model("cpu")
    res = {"prefixes": {}}
    for p in PREFIXES:
        ids, txt = gen(m, lv, p)
        res["prefixes"][p] = {"ids": ids, "text": txt, "full": p + txt}
        print(f"[正确加载] {p!r} -> {txt!r}  ids={ids}", flush=True)
    # 错误加载对照（strict=False，3 个 bias 没进来）
    m0 = LifeModel(cfg, lv.end_ids).eval()
    m0.load_state_dict(sd, strict=False)
    res["naive_prefixes"] = {}
    for p in PREFIXES:
        ids, txt = gen(m0, lv, p)
        res["naive_prefixes"][p] = {"ids": ids, "text": txt}
        print(f"[错误加载] {p!r} -> {txt!r}", flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(r"C:\权重研究\tmp_psi\verify_large_open_gen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()