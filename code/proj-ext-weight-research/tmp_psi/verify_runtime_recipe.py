# -*- coding: utf-8 -*-
"""大配置整套运行时验证 · 第4步：小尺度配方 mechanics。
交织教 3 事实 + 3 日常句 ×20 轮，每 10 轮 life.sleep()。量教前/教后贪心输出与未教探针的变化。
mechanics（学习管线是否运转）与 capability（编译模型是否学得会）分开记账。
只读 D:\研究\life；结果写 C:\权重研究\reverse_35b\verify_runtime_large_recipe.json。"""
import sys, os, json, time, traceback
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
torch.set_default_dtype(torch.float32)
from life.model.vocab import BPEVocab
from life.model import vocab as V
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.model.memory import PKMemory
from life.run.life import Life
from life.run.sleep import upper_params

SKEL = r"C:\权重研究\tmp_psi\verify_large_skeleton.pt"
RES = r"C:\权重研究\reverse_35b\verify_runtime_large_recipe.json"
WORK = r"C:\权重研究\tmp_psi\verify_life_recipe"

# 环境级替身（同 smoke）：本环境 torch 2.4.1 Windows zip 写 >2GB 单张量损坏 → legacy 格式
_orig_torch_save = torch.save
def _legacy_save(*a, **k):
    k.setdefault("_use_new_zipfile_serialization", False)
    return _orig_torch_save(*a, **k)
torch.save = _legacy_save

FACTS = ["珠穆朗玛峰高8848米。", "长江全长6300千米。", "地球半径6371千米。"]
DAILY = ["今天天气很好。", "他每天早上跑步。", "妈妈在厨房做饭。"]
PROBES = ["春天来了花都开了。", "夜晚的星星特别明亮。", "孩子们在公园里放风筝。"]
QUERIES = ["珠穆朗玛峰高", "长江全长", "地球半径"]

def build_model():
    torch.manual_seed(0)
    lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
    ck = torch.load(SKEL, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = LifeModel(cfg, lv.end_ids).eval().float()
    H = 1; d = cfg.d; HD = cfg.dk
    for li in [0, 1, 2, 4, 6]:
        m.blocks[li].mix.wb.bias = torch.nn.Parameter(torch.full((H,), -10.0))
    swa3 = m.blocks[3].mix
    swa3.wq = torch.nn.Linear(d, HD, bias=True).float()
    swa3.wk = torch.nn.Linear(d, HD, bias=True).float()
    m.blocks[5].ffn.w1 = torch.nn.Linear(d, d, bias=True).float()
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m, lv, cfg

@torch.no_grad()
def greedy(life, prefix, n=16):
    """独立只读上下文的贪心续写（不入库、不动生活状态）。"""
    m, lv = life.m, life.v
    ctx = m.new_ctx(1, [life.lib], identity=[life.identity])
    ctx.write = False; ctx.record_calls = False
    ctx.pos = ctx.reset_pos = life.ctx.pos
    ids = lv.encode(prefix)
    lg = m(torch.tensor([ids]), ctx, window=life.window)["logits"][0, -1]
    out = []
    for _ in range(n):
        t = int(lg.argmax())
        if t == V.STOP:
            break
        out.append(t)
        lg = m(torch.tensor([[t]]), ctx, window=life.window)["logits"][0, -1]
    return lv.decode(out)

@torch.no_grad()
def nll_of(life, text):
    """独立只读上下文里整句的逐 token 平均 NLL。"""
    m, lv = life.m, life.v
    ctx = m.new_ctx(1, [life.lib], identity=[life.identity])
    ctx.write = False; ctx.record_calls = False
    ctx.pos = ctx.reset_pos = life.ctx.pos
    ids = lv.encode(text)
    out = m(torch.tensor([ids[:-1]]), ctx, targets=torch.tensor([ids[1:]]), window=life.window)
    return float(out["nll"].mean())

def main():
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    m, lv, cfg = build_model()
    life = Life(m, lv, TorchLibrary(cfg.card_dim), window=128, temp=0.5,
                sleep=dict(steps=6, rep_len=128, lr=2e-3), path=WORK)
    life.birth("我是配方验证主体。")
    # mechanics 记账：上层参数与值表的改动量
    up = upper_params(m)
    up0 = [p.detach().clone() for p in up]
    V0 = m.mem_values.weight.data.clone()
    pkm = m.blocks[5].ffn
    pkm.record = []
    R = {"recipe": {"facts": FACTS, "daily": DAILY, "probes": PROBES, "queries": QUERIES,
                    "rounds": 20, "sleep_every": 10, "sleep_cfg": dict(steps=6, rep_len=128, lr=2e-3)},
         "errors": []}
    R["before"] = {"greedy_queries": {q: greedy(life, q) for q in QUERIES},
                   "greedy_daily": {s: greedy(life, s[:-1]) for s in DAILY},
                   "nll_facts": {s: nll_of(life, s) for s in FACTS},
                   "nll_probes": {s: nll_of(life, s) for s in PROBES}}
    print("[before]", json.dumps(R["before"], ensure_ascii=False), flush=True)
    rounds = []
    for r in range(20):
        tr = time.time()
        order = []
        for f, d in zip(FACTS, DAILY):
            life.tick([("<外>", f)])
            life.tick([("<外>", d)])
            order += [f, d]
        rec = {"round": r + 1, "seconds": round(time.time() - tr, 2),
               "pos": life.ctx.pos, "lib_n": life.lib.n, "online_steps": life.online_steps}
        if (r + 1) % 10 == 0:
            ts = time.time()
            life.sleep()
            rec["sleep_seconds"] = round(time.time() - ts, 2)
            rec["sleep_log_last"] = life.sleeper.log[-1] if life.sleeper.log else None
        rounds.append(rec)
        print(f"[round{r+1}] {rec}", flush=True)
    R["rounds"] = rounds
    R["after"] = {"greedy_queries": {q: greedy(life, q) for q in QUERIES},
                  "greedy_daily": {s: greedy(life, s[:-1]) for s in DAILY},
                  "nll_facts": {s: nll_of(life, s) for s in FACTS},
                  "nll_probes": {s: nll_of(life, s) for s in PROBES}}
    print("[after]", json.dumps(R["after"], ensure_ascii=False), flush=True)
    # ---- mechanics 账 ----
    d_up = [float((p.detach() - q).abs().max()) for p, q in zip(up, up0)]
    Vd = m.mem_values.weight.data
    row_changed = (Vd != V0).any(-1)
    grids = torch.cat([t.reshape(-1) for t in pkm.record]) if pkm.record else torch.zeros(0, dtype=torch.long)
    read_rows = grids.unique()
    changed_rows = row_changed.nonzero().flatten()
    read_set = set(read_rows.tolist())
    changed_offread = [int(j) for j in changed_rows.tolist() if j not in read_set]
    pkm.record = None
    R["mechanics"] = {
        "upper_params_n": len(up),
        "upper_changed_n": sum(1 for x in d_up if x > 0),
        "upper_max_abs_delta": max(d_up),
        "value_rows_read": int(read_rows.numel()),
        "value_rows_changed": int(row_changed.sum()),
        "value_rows_changed_not_read": len(changed_offread),
        "value_max_abs_delta": float((Vd - V0).abs().max()),
        "sleep_records": life.sleeper.log,
        "online_steps": life.online_steps,
        "lib_n": life.lib.n,
        "ok": None}
    R["mechanics"]["ok"] = (R["mechanics"]["upper_changed_n"] > 0
                            and R["mechanics"]["value_rows_changed"] > 0
                            and len(changed_offread) == 0
                            and len(life.sleeper.log) >= 2)
    # ---- capability 账（如实，不判 mechanics）----
    R["capability"] = {
        "fact_nll_delta": {s: R["after"]["nll_facts"][s] - R["before"]["nll_facts"][s] for s in FACTS},
        "probe_nll_delta_unexplained": {s: R["after"]["nll_probes"][s] - R["before"]["nll_probes"][s] for s in PROBES},
        "query_greedy_changed": {q: R["before"]["greedy_queries"][q] != R["after"]["greedy_queries"][q] for q in QUERIES},
        "note": "编译模型可能学不动；这里只记录变化，不据此判 mechanics"}
    R["seconds_total"] = round(time.time() - t0, 2)
    with open(RES, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=str)
    print(f"[done] mechanics_ok={R['mechanics']['ok']} total={R['seconds_total']}s", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        with open(RES, "w", encoding="utf-8") as f:
            json.dump({"ok": False, "error": traceback.format_exc()}, f, ensure_ascii=False, indent=1)
        sys.exit(1)