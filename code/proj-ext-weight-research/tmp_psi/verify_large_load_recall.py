# 验证 life_gen_massive1024.pt 的正确加载配方 + CPU 召回子集。
# 只读 D:\研究\life；本脚本只写 C:\权重研究 下自己的产物。
# 用法: verify_large_load_recall.py --limit 800 [--device cpu|dml] [--save-json 路径]
import sys, json, os, time, argparse
sys.path.insert(0, r"D:\研究\life")
import numpy as np
import torch

CKPT = r"C:\权重研究\transfer_35b_9b\life_gen_massive1024.pt"
VOCAB = r"D:\研究\life\vocab\bpe_32k\vocab.json"
PROG = r"C:\权重研究\reverse_35b\complete_program.json"
EMB = r"C:\权重研究\transfer_35b_9b\life_emb_str.npy"


def build_skeleton(cfg, end_ids, device):
    """按构建脚本 life_gen_massive1024_gpu.py 的构造方式重建模块形状（数值全部来自 checkpoint）。
    结构性改动只有三处（其余全是 .data 赋值，不改 state_dict 键集）：
      1. blocks[3].mix.wq / wk → nn.Linear(d, HD, bias=True)   (构建脚本 36 行)
      2. blocks[5].ffn.w1     → nn.Linear(d, d,  bias=True)   (构建脚本 118 行)
      3. GDN 的 wb.bias / pkm.wg.bias 本来就是带 bias 的 Linear，无需改。
    """
    from life.model.model import LifeModel
    m = LifeModel(cfg, end_ids)
    d, HD = cfg.d, cfg.dk
    swa3 = m.blocks[3].mix
    swa3.wq = torch.nn.Linear(d, HD, bias=True)
    swa3.wk = torch.nn.Linear(d, HD, bias=True)
    pkm = m.blocks[5].ffn
    pkm.w1 = torch.nn.Linear(d, d, bias=True)
    return m.to(device).float()


def load_model(device="cpu", verbose=True):
    from life.model.vocab import BPEVocab
    lv = BPEVocab.from_file(VOCAB)
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg, sd, Pk = blob["cfg"], blob["state_dict"], blob["Pk"]
    m = build_skeleton(cfg, lv.end_ids, device)
    res = m.load_state_dict(sd, strict=True)
    m.eval()
    if verbose:
        print(f"[load] strict=True OK  missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}", flush=True)
        print(f"[load] cfg: d={cfg.d} heads={cfg.heads} dk={cfg.dk} chunk={cfg.chunk} window_max={cfg.window_max} "
              f"pkm_sub={cfg.pkm_sub} pkm_heads={cfg.pkm_heads} pkm_k={cfg.pkm_k} pkm_dq={cfg.pkm_dq} vocab={cfg.vocab_size}", flush=True)
    return m, cfg, lv, Pk, sd


def wrong_load_counts(cfg, end_ids, sd):
    """对照：直接 LifeModel(cfg) + strict=False 会留多少键没加载（任务背景说 162）。"""
    from life.model.model import LifeModel
    m0 = LifeModel(cfg, end_ids)
    r0 = m0.load_state_dict(sd, strict=False)
    del m0
    return len(r0.missing_keys), len(r0.unexpected_keys)


def make_pairs(lv, limit=0):
    """与构建脚本 61–74 行完全相同的 READ/WTOK 重算。"""
    prog = json.load(open(PROG, encoding="utf-8"))
    READ, WTOK = [], []
    for L, exps in prog.items():
        for eid, e in exps.items():
            rids = []
            for t in e.get("read", []):
                if not t.startswith("[PAD"):
                    ids = lv.encode(t.strip())
                    if ids:
                        rids += ids
            wt = [t for t in e.get("write", []) if not t.startswith("[PAD")]
            if rids and wt:
                wids = lv.encode(wt[0].strip())
                if wids:
                    READ.append(rids[:8]); WTOK.append(wids[0])
    if limit:
        READ, WTOK = READ[:limit], WTOK[:limit]
    return READ, WTOK


def readout_enK(lv, Pk):
    """构建脚本 125 行：enK = emb[:V] @ Pk.T，再按行归一化。emb 是 [V,512] float64。"""
    emb = np.load(EMB).astype(np.float64)
    enK = emb[:lv.size] @ Pk.astype(np.float64).T
    return enK / (np.linalg.norm(enK, axis=1, keepdims=True) + 1e-9)


def recall(m, lv, Pk, READ, WTOK, device, log_every=200):
    from life.model.lib import TorchLibrary
    K = slice(256, 512)
    enK = readout_enK(lv, Pk)            # [V,256]
    ok = 0
    t0 = time.time()
    preds = []
    for i, rids in enumerate(READ):
        lib = TorchLibrary(card_dim=512, dtype=torch.float32, device=device)
        ctx = m.new_ctx(1, [lib], identity=[[]])
        with torch.no_grad():
            o = m(torch.tensor([rids], device=device), ctx, window=128)
        h = o["h"][0, -1].float().cpu().numpy().astype(np.float64)
        hk = h[K]; hn = hk / (np.linalg.norm(hk) + 1e-9)
        pred = int(np.argmax(enK @ hn))
        preds.append(pred)
        ok += (pred == WTOK[i])
        if log_every and (i % log_every == 0 or i == len(READ) - 1):
            print(f"  recall {i+1}/{len(READ)} {ok/(i+1)*100:.2f}%  {time.time()-t0:.0f}s", flush=True)
    return ok, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-json", default="")
    ap.add_argument("--save-pairs", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "dml":
        import torch_directml
        device = torch_directml.device()
    t0 = time.time()
    m, cfg, lv, Pk, sd = load_model(device)
    wm, wu = wrong_load_counts(cfg, lv.end_ids, sd)
    print(f"[对照] 裸 LifeModel+strict=False: missing={wm} unexpected={wu}", flush=True)
    READ, WTOK = make_pairs(lv, args.limit)
    print(f"[pairs] N={len(READ)} (limit={args.limit})", flush=True)
    if args.save_pairs:
        np.savez(args.save_pairs, READ=np.array(READ, dtype=object), WTOK=np.array(WTOK, dtype=np.int64))
    ok, preds = recall(m, lv, Pk, READ, WTOK, device)
    out = {"device": str(device), "n": len(READ), "ok": ok, "pct": ok / len(READ) * 100,
           "strict_missing": 0, "strict_unexpected": 0,
           "naive_strict_false_missing": wm, "naive_strict_false_unexpected": wu,
           "seconds": time.time() - t0, "preds": preds}
    print(f"[结果] {ok}/{len(READ)} = {ok/len(READ)*100:.2f}%  用时 {time.time()-t0:.0f}s", flush=True)
    if args.save_json:
        json.dump(out, open(args.save_json, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()