# -*- coding: utf-8 -*-
"""大配置整套运行时验证 · 第2/3步：Life 冒烟（tick/perceive/feed/sleep/save-load）+ 配置依赖假设实测。
只读 D:\研究\life；结果写 C:\权重研究\reverse_35b\verify_runtime_large_smoke.json。"""
import sys, os, json, time, math, tempfile, traceback
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
torch.set_default_dtype(torch.float32)
import numpy as np
from life.model.vocab import BPEVocab
from life.model import vocab as V
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.model.memory import PKMemory
from life.run.life import Life
from life.run.sleep import upper_params, WORLD_SOURCES, FREEZE_WRITE_GATE, FREEZE_TIME_SCALE
from life.train.train import make_opt

# ---- 验证脚本内的环境级替身（不改 D:\研究\life 任何文件）----
# 实测：本环境 torch 2.4.1+cpu Windows 上，默认 zip 序列化写 >2GB 单张量（mem_values 1024²×512 fp32 = 2GiB）
# 产出的文件 zip 目录偏移损坏，重载报 "PytorchStreamReader failed reading zip archive"。
# legacy 格式（_use_new_zipfile_serialization=False）往返正常（原构建脚本正是用它交付的）。
# 这里只在验证进程内把 torch.save 默认切到 legacy，让 Life.save / save_weights 能跑通整套；
# 对源码的正式修法在最终报告列出（life.py:99、sleep.py:282）。
_orig_torch_save = torch.save
def _legacy_save(*a, **k):
    k.setdefault("_use_new_zipfile_serialization", False)
    return _orig_torch_save(*a, **k)
torch.save = _legacy_save

SKEL = r"C:\权重研究\tmp_psi\verify_large_skeleton.pt"
RES = r"C:\权重研究\reverse_35b\verify_runtime_large_smoke.json"
WORK = r"C:\权重研究\tmp_psi\verify_life_work"

R = {"checks": {}, "errors": [], "findings": []}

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

def snap(life):
    return {"pos": life.ctx.pos, "lib_n": life.lib.n, "n_base": life.lib.n_base,
            "online_steps": life.online_steps, "tail_len": len(life.tail),
            "sleeper_log_n": len(life.sleeper.log)}

def main():
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    m, lv, cfg = build_model()
    life = Life(m, lv, TorchLibrary(cfg.card_dim), window=128, temp=0.5,
                sleep=dict(steps=6, rep_len=128, lr=2e-3), path=os.path.join(WORK, "A"))
    C = R["checks"]
    C["construct"] = {"ok": True, "n_opts": len(life.opts),
                      "opt_types": [type(o).__name__ for o in life.opts],
                      "online": life.online, "error_scaled_lr": life.error_scaled_lr,
                      "explore_online": [b.ffn.explore_online for b in m.blocks if isinstance(b.ffn, PKMemory)],
                      "sparse_grad_default": [b.ffn.sparse_grad for b in m.blocks if isinstance(b.ffn, PKMemory)],
                      "FREEZE_WRITE_GATE": FREEZE_WRITE_GATE, "FREEZE_TIME_SCALE": FREEZE_TIME_SCALE}
    life.birth("我是大配置验证主体。")

    # ---- tick 冒烟 ----
    ticks = []
    for k in range(3):
        tt = time.time()
        tk = life.tick([("<外>", "今天天气很好。")])
        ticks.append({"mode": tk.mode, "text": tk.text, "wait": tk.wait, "seconds": round(time.time() - tt, 2),
                      **snap(life)})
        print(f"[tick{k}] {tk.mode} text={tk.text!r} {snap(life)}", flush=True)
    C["ticks"] = ticks
    C["lib_grew_after_ticks"] = life.lib.n > 0

    # ---- perceive 带 mask ----
    tt = time.time()
    ids = lv.encode("太阳从东边升起。")
    toks = [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF]
    mask = [False] + [True] * len(ids) + [False, False]
    lg = life.perceive(toks, mask)
    C["perceive"] = {"ok": lg is not None, "seconds": round(time.time() - tt, 2),
                     "online_steps": life.online_steps, **snap(life)}

    # ---- pick_replay ----
    pr = life.pick_replay(3, sources=WORLD_SOURCES)
    C["pick_replay"] = {"ok": len(pr) > 0, "picks": pr,
                        "sources": [life.lib.source[j] for j in pr],
                        "texts": [lv.decode(life.lib.tokens[j]) for j in pr]}

    # ---- sleep（含 consolidate / save）----
    tt = time.time()
    life.sleep()
    C["sleep1"] = {"ok": True, "seconds": round(time.time() - tt, 2),
                   "log": life.sleeper.log, **snap(life)}
    print(f"[sleep1] {life.sleeper.log} {snap(life)}", flush=True)

    # ---- 再喂几条 + 第二次 sleep，确认 d_new/d_old 有数 ----
    for s in ["北京是中国的首都。", "水在一百度沸腾。", "猫喜欢吃鱼。"]:
        life.tick([("<外>", s)])
    tt = time.time()
    life.sleep()
    C["sleep2"] = {"ok": True, "seconds": round(time.time() - tt, 2),
                   "log": life.sleeper.log, **snap(life)}
    print(f"[sleep2] {life.sleeper.log} {snap(life)}", flush=True)
    C["sleep_log_has_deltas"] = any(r.get("d_new") is not None for r in life.sleeper.log)
    C["dream_prototypes_total"] = sum(r.get("prototypes", 0) for r in life.sleeper.log)

    # ---- save/load 往返 ----
    life.save()
    before_sd = {k: v.clone() for k, v in m.state_dict().items()}
    before = {"snap": snap(life), "lib_tokens": [list(t) for t in life.lib.tokens],
              "lib_end_pos": list(life.lib.end_pos), "lib_source": list(life.lib.source),
              "lib_sal": list(life.lib.sal), "lib_ptr": list(life.lib.ptr),
              "lib_level": list(life.lib.level), "lib_nxt": list(life.lib.nxt),
              "lib_base": life.lib.base.clone(),
              "lib_content": [c.clone() for c in life.lib.content],
              "co_counts": dict(life.lib.co_counts),
              "tail": list(life.tail), "identity": life.identity,
              "gdn_S": {l: st["S"].clone() for l, st in life.ctx.gdn.items()},
              "rng": life.rng.get_state().clone(),
              "kv": {l: {k: v.clone() for k, v in st.items()} for l, st in life.ctx.kv.items()},
              "sleeper_last_n": life.sleeper.last_n, "sleeper_log": list(life.sleeper.log)}
    tt = time.time()
    m2, lv2, cfg2 = build_model()
    life2 = Life(m2, lv2, TorchLibrary(cfg2.card_dim), window=128, temp=0.5,
                 sleep=dict(steps=6, rep_len=128, lr=2e-3), path=os.path.join(WORK, "A"))
    snap_equal = before["snap"] == snap(life2)
    tail_equal = before["tail"] == list(life2.tail)
    ident_equal = before["identity"] == life2.identity
    rng_equal = torch.equal(before["rng"], life2.rng.get_state())
    sleeper_equal = before["sleeper_last_n"] == life2.sleeper.last_n and before["sleeper_log"] == life2.sleeper.log
    diffs = []
    for k, v in before_sd.items():
        if not torch.equal(v, m2.state_dict()[k]):
            diffs.append(k)
    if diffs:
        R["errors"].append(f"save/load 模型权重不一致: {diffs[:10]}")
    lib2 = life2.lib
    lib_ok = (before["lib_tokens"] == [list(t) for t in lib2.tokens]
              and before["lib_end_pos"] == list(lib2.end_pos)
              and before["lib_source"] == list(lib2.source)
              and before["lib_sal"] == list(lib2.sal)
              and before["lib_ptr"] == list(lib2.ptr)
              and before["lib_level"] == list(lib2.level)
              and before["lib_nxt"] == list(lib2.nxt)
              and torch.equal(before["lib_base"], lib2.base)
              and all(torch.equal(a, b) for a, b in zip(before["lib_content"], lib2.content))
              and before["co_counts"] == lib2.co_counts)
    gdn_ok = all(torch.equal(before["gdn_S"][l], st["S"]) for l, st in life2.ctx.gdn.items())
    kv_ok = all(torch.equal(before["kv"][l][k], v) for l, st in life2.ctx.kv.items() for k, v in st.items())
    # 同 rng 状态下继续走同一拍，输出应逐位一致
    items = [("<外>", "月亮围着地球转。")]
    tk1 = life.tick(items)
    tk2 = life2.tick(items)
    C["save_load"] = {"seconds": round(time.time() - tt, 2),
                      "model_equal": not diffs, "lib_equal": lib_ok,
                      "gdn_equal": gdn_ok, "kv_equal": kv_ok,
                      "snap_equal": snap_equal, "tail_equal": tail_equal,
                      "identity_equal": ident_equal, "rng_equal": rng_equal,
                      "sleeper_equal": sleeper_equal,
                      "next_tick_equal": (tk1.mode, tk1.text, tk1.wait) == (tk2.mode, tk2.text, tk2.wait),
                      "next_tick": [tk1.mode, tk1.text, tk2.mode, tk2.text]}
    C["save_load"]["ok"] = all(C["save_load"][k] for k in
                               ("model_equal", "lib_equal", "gdn_equal", "kv_equal", "snap_equal",
                                "tail_equal", "identity_equal", "rng_equal", "sleeper_equal", "next_tick_equal"))
    print(f"[save_load] {C['save_load']}", flush=True)

    # ---- 假设1: upper_params 在 pkm_layers=(5,) n_lo=2 ----
    up = upper_params(m)
    up_names = {id(p): n for n, p in m.named_parameters()}
    up_list = sorted(up_names[id(p)] for p in up)
    frozen_viol = [n for n in up_list if n.split(".")[0] in ("emb", "fnorm", "ret_norm", "wc_ret", "wq_ret")
                   or (n.startswith("blocks.") and int(n.split(".")[1]) < 2)]
    has_pkm = [n for n in up_list if n.startswith("blocks.5.ffn")]
    C["upper_params"] = {"n": len(up), "violations": frozen_viol,
                         "pkm_trainable": has_pkm, "mem_values_in": "mem_values.weight" in up_list,
                         "names": up_list}
    # make_opt 分组核对
    o_types = [type(o).__name__ for o in life.opts]
    groups = [{"opt": type(o).__name__, "n": len(g["params"]), "lr_mult": g.get("lr_mult"),
               "lr": g["lr"], "wd": g.get("weight_decay")}
              for o in life.opts for g in o.param_groups]
    C["make_opt_cpu"] = {"types": o_types, "groups": groups}

    # ---- 假设2: grow_memory remap 在 pkm_sub=1024 ----
    tt = time.time()
    # 先走一步在线学习（用当前绝对位置，保持 end_pos 单调）让 SparseAdam 有状态
    tids = lv.encode("测试生长前的一步学习。")
    life.learn_replay(tids, [True] * len(tids), life.ctx.pos + len(tids) - 1)
    pkm = m.blocks[5].ffn
    probe_rows = [0, 1, 1023, 1024, 500000, 1024 * 1024 - 1]
    old_vals = m.mem_values.weight.data[probe_rows].clone()
    old_k1 = pkm.k1.data.clone(); old_k2 = pkm.k2.data.clone()
    sa = [o for o in life.opts if type(o).__name__ == "SparseAdam"][0]
    Vp = m.mem_values.weight
    had_state = Vp in sa.state and "exp_avg" in sa.state[Vp]
    st_before = None
    ea_old_clone = None
    if had_state:
        ea = sa.state[Vp]["exp_avg"]
        st_before = {"is_sparse": ea.is_sparse, "shape": list(ea.shape),
                     "rows": ea.coalesce().indices()[0].tolist() if ea.is_sparse else None}
        ea_old_clone = ea.clone()
    life.grow_memory(1025)
    n_new = cfg.pkm_sub
    exp_rows = [(r // 1024) * 1025 + r % 1024 for r in probe_rows]
    vals_ok = all(torch.equal(old_vals[i], m.mem_values.weight.data[exp_rows[i]]) for i in range(len(probe_rows)))
    k_ok = torch.equal(old_k1, pkm.k1.data[:, :1024]) and torch.equal(old_k2, pkm.k2.data[:, :1024])
    Vp2 = m.mem_values.weight
    sa2 = [o for o in life.opts if type(o).__name__ == "SparseAdam"][0]
    st_after = None
    if Vp2 in sa2.state and "exp_avg" in sa2.state[Vp2]:
        ea = sa2.state[Vp2]["exp_avg"]
        st_after = {"is_sparse": ea.is_sparse, "shape": list(ea.shape),
                    "rows": ea.coalesce().indices()[0].tolist() if ea.is_sparse else None}
    # 稠密矩 remap 逐行核对：旧行内容应原样搬到 (i1*1025+i2)，其余新增行应为 0
    dense_remap_ok = None
    if ea_old_clone is not None and st_after and not st_after["is_sparse"]:
        ea_new = sa2.state[Vp2]["exp_avg"]
        mapped = (torch.arange(1024 * 1024) // 1024) * 1025 + torch.arange(1024 * 1024) % 1024
        moved_ok = torch.equal(ea_new[mapped], ea_old_clone)
        mask_new = torch.ones(1025 * 1025, dtype=torch.bool); mask_new[mapped] = False
        zeros_ok = bool((ea_new[mask_new] == 0).all())
        dense_remap_ok = moved_ok and zeros_ok
    rows_mapped_ok = None
    if st_before and st_before["rows"] and st_after and st_after["rows"]:
        want = sorted({(r // 1024) * 1025 + r % 1024 for r in st_before["rows"]})
        rows_mapped_ok = sorted(st_after["rows"]) == want
    # 生长后前向（位置沿 ctx.pos 单调）+ 一步学习 + save/load
    fwd_ok, learn_ok, sl_ok, err = True, True, True, None
    try:
        with torch.no_grad():
            ctxg = m.new_ctx(1, [life.lib], identity=[life.identity])
            ctxg.pos = ctxg.reset_pos = life.ctx.pos
            gids = lv.encode("生长后前向。")
            m(torch.tensor([gids]), ctxg, window=128)
        gids2 = lv.encode("生长后再学一步。")
        life.learn_replay(gids2, [True] * len(gids2), life.ctx.pos + len(gids2) - 1)
        life.save()
        m3, lv3, cfg3 = build_model()
        # 加载路径的骨架 pkm_sub 还是 1024：Life._load_full_state 直接 strict load，应先失败（记为发现）
        try:
            life3 = Life(m3, lv3, TorchLibrary(cfg3.card_dim), window=128, temp=0.5,
                         sleep=dict(steps=6, rep_len=128, lr=2e-3), path=os.path.join(WORK, "A"))
            sl_ok = True
            sl_note = "未先生长即加载成功（意外，需查）"
        except Exception as e:
            sl_ok = False
            err = f"{type(e).__name__}: {str(e)[:400]}"
            sl_note = ("Life.__init__ 在 life.py:57 对 weights.pt 严格 load_state_dict，骨架 pkm_sub=1024 与存档 1025 形状不符；"
                       "调用方须先按存档 cfg 构造/生长模型再建 Life")
            R["findings"].append(f"grow_memory 后 save/load：按原 cfg 重建模型直接加载失败（{type(e).__name__}），须先 grow_memory 到存档尺寸。{err}")
            # 正确姿势：先长到 1025 再建 Life
            m3.grow_memory(1025)
            life3 = Life(m3, lv3, TorchLibrary(cfg3.card_dim), window=128, temp=0.5,
                         sleep=dict(steps=6, rep_len=128, lr=2e-3), path=os.path.join(WORK, "A"))
            sl_ok_after_pregrow = all(torch.equal(m.state_dict()[k], v) for k, v in m3.state_dict().items())
    except Exception as e:
        fwd_ok = False
        err = traceback.format_exc()
        R["errors"].append(f"grow_memory 后前向/学习失败: {err}")
    C["grow_memory"] = {"seconds": round(time.time() - tt, 2),
                        "old_values_preserved": vals_ok, "old_halfkeys_preserved": k_ok,
                        "new_sub": n_new, "sparseadam_had_state": had_state,
                        "opt_state_before": st_before, "opt_state_after": st_after,
                        "opt_rows_remapped": rows_mapped_ok, "dense_moment_remap_ok": dense_remap_ok,
                        "forward_ok": fwd_ok, "learn_after_ok": learn_ok,
                        "save_load_direct_ok": sl_ok, "save_load_note": sl_note if not sl_ok else None,
                        "save_load_after_pregrow_ok": locals().get("sl_ok_after_pregrow")}
    print(f"[grow_memory] vals_ok={vals_ok} k_ok={k_ok} rows_mapped={rows_mapped_ok} direct_load={sl_ok} pregrow_load={locals().get('sl_ok_after_pregrow')}", flush=True)

    # ---- 假设3: rep_len 默认256 > window_max128（在 life2 上试，不动 life 的主存档）----
    tt = time.time()
    try:
        m4, lv4, cfg4 = build_model()
        life4 = Life(m4, lv4, TorchLibrary(cfg4.card_dim), window=128, temp=0.5,
                     sleep=None, path=os.path.join(WORK, "B"))  # 默认 rep_len=256 steps=24
        life4.birth("我是默认睡眠参数主体。")
        for s in ["春天来了花都开了。", "他每天早上跑步锻炼身体。", "图书馆里有很多有趣的书。",
                  "夜晚的星星特别明亮。", "孩子们在公园里放风筝。", "山上的泉水清澈见底。"]:
            life4.tick([("<外>", s)])
        life4.sleep()
        C["rep_len256_default"] = {"ok": True, "seconds": round(time.time() - tt, 2),
                                   "log": life4.sleeper.log,
                                   "note": "rep_len=256 > window_max=128：learn_replay 一次前向 256 token，窗口内注意力只看 128，RoPE 相对位置正常"}
    except Exception as e:
        C["rep_len256_default"] = {"ok": False, "error": traceback.format_exc()}
        R["errors"].append("rep_len256 默认睡眠失败: " + str(e))

    # ---- 假设4: card_dim512 与库 ----
    lib = life.lib
    cards = lib.cards(torch.arange(min(lib.n, 8)))
    norms = cards.norm(dim=-1)
    C["card_dim512"] = {"lib_D": lib.D, "cfg_card_dim": cfg.card_dim, "cards_shape": list(cards.shape),
                        "norm_min": float(norms.min()), "norm_max": float(norms.max()),
                        "expected_norm": math.sqrt(cfg.card_dim),
                        "ok": lib.D == cfg.card_dim and bool(((norms - math.sqrt(cfg.card_dim)).abs() < 1.5).all())}

    # ---- 假设5: loss_w ----
    lw = m.loss_w
    C["loss_w"] = {"shape": list(lw.shape), "vocab_size": cfg.vocab_size,
                   "n_half": int((lw == 0.5).sum()), "low_weight_ids": sorted(V.LOW_WEIGHT),
                   "ok": lw.shape[0] == cfg.vocab_size}

    # ---- 假设6: MODE_IDS pick ----
    logits = torch.randn(cfg.vocab_size)
    logits[V.MODE_IDS[0]] = 10.0
    life.temp = 0.0
    picked = life.pick(logits, V.MODE_IDS)
    life.temp = 0.5
    C["mode_pick"] = {"ok": picked == V.MODE_IDS[0] and max(V.MODE_IDS) < lv.size,
                      "mode_ids": V.MODE_IDS, "picked": picked}

    # ---- 假设7: _scan/_units unit_cap/min_gap 与 chunk8 ----
    from life.model.model import UnitState
    long_text = "这是一句用来测试切句上限的很长的句子" * 8 + "。"
    lids = lv.encode(long_text)
    st = UnitState()
    ev, offs = m._scan(lids, st)
    ulens = [e[5] for e in ev]
    C["scan_unit_cap"] = {"n_tokens": len(lids), "unit_lens": ulens,
                          "max_unit_len": max(ulens) if ulens else 0, "unit_cap": cfg.unit_cap,
                          "min_gap": cfg.min_gap, "chunk": cfg.chunk,
                          "ok": (not ulens) or max(ulens) <= cfg.unit_cap}
    # chunk=8 分块 vs 逐步递推逐位一致性（GDN 数学等价，CPU）
    g = m.blocks[4].mix
    x = torch.randn(1, 20, cfg.d)
    with torch.no_grad():
        o_rec, S_rec = g(x, None, impl="recurrent")
        o_chk, S_chk = g(x, None, impl="chunk")
    err_o = float((o_rec - o_chk).abs().max()); err_s = float((S_rec["S"] - S_chk["S"]).abs().max())
    C["gdn_chunk8_equiv"] = {"max_out_err": err_o, "max_state_err": err_s, "ok": err_o < 1e-4 and err_s < 1e-4}

    R["ok"] = len(R["errors"]) == 0
    R["seconds_total"] = round(time.time() - t0, 2)
    with open(RES, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=str)
    print(f"[done] errors={R['errors']} total={R['seconds_total']}s -> {RES}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        R["ok"] = False
        R["fatal"] = traceback.format_exc()
        with open(RES, "w", encoding="utf-8") as f:
            json.dump(R, f, ensure_ascii=False, indent=1, default=str)
        sys.exit(1)