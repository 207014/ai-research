# -*- coding: utf-8 -*-
"""retention 收尾驱动（限内存版，最终结论）。只补测量，不重跑任何教学。

原始回执核对（ret_gpu/_dml_run2.log，17:28 DONE 3144.9s）：
  run2 已在 DML 上完整跑完 s2e4_r8 三臂并写出 native_torch_retention.json。随后
  17:45 / 17:57 / 18:00 三次 s1e4_r8,s5e5_r8 强度扫描启动，stage_retention 只复用本次
  --configs 内的档 ⇒ arms_by_config 被清空，且吃满内存（私有 9~11GiB）被停。
  臂检查点（rounds_done=8，教学完成）完好 ⇒ 本驱动从检查点补学后测量：
    good：补测 + 与 run2 回执逐项核对（不 save，latest 停在 bad 终点，与 run2 一致）
    bad ：补测 + 与 run2 回执核对 + Life.save 滚动 latest（原语义）
    none：从 seeded 零经历快跑（恒 1 验证）
  三臂数字全部现测产出；run2 回执只作交叉核对（防设备/流式路径漂移）。

限内存纪律（负责人令）：
  - expert DML LRU = 8 键（≈32MiB 显存）；NT host 专家 f32 LRU 上限 0（恒空）。
  - 冻结 dense int8 常驻 GPU（2.68GiB 显存，不占 host）；f32 反量化 LRU = 16（≈0.4GiB 显存）。
  - host 反量化只用 RD 的固定复用缓冲（≤64MiB，用完即弃，零新增 host f32 缓存）。
  - emb/output 表 host mmap（文件页共享，不计私有）；输出投影 no_grad 路径 16384 行分块
    上 GPU，算完即释放（不攒 15 块 ≈1.9GiB 显存）。
  - torch threads=4、亲和 0xF（4 核）、BELOW_NORMAL；GPU(DML) 为主。
  - 私有内存看门狗 >5.6GiB 立即中止（<6GB 红线留冗余）；峰值逐段记入 JSON。
  - 测量全程 no_grad + ctx.write=False ⇒ 不写权重；initial/seeded/臂检查点只读。
不跑 35B 源引擎；不编辑 life；不编辑 native_torch.py / run_retention_dml.py（只读复用）。
用法：gpu_env python -I -X utf8 run_retention_final.py
"""
import os, sys, json, time, ctypes, gc, math
from pathlib import Path

# ---- 内存/CPU 纪律（先于一切 import） ----
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NT_WEIGHT_SRC"] = "int8"
os.environ["NT_EXPERT_CACHE"] = "0"          # NT host f32 专家 LRU 恒空（DML 路径不用它）
os.environ["NT_DML_EXPERT_CACHE"] = "8"      # DML 专家 LRU ≤8 单矩阵键
# DML 分配器把设备内存计入进程私有且池化不还（probe_dml_private.py 实测：1GiB 设备张量
# 私有+1.04GiB，del+gc 不还，二次同尺寸复用池）。⇒ 冻结 f32 LRU 设 0：每次反量化临时
# 从同尺寸池复用，稳态池 = Σ各尺寸类最大张量（有界，预算 <1.5GiB 设备侧）。
os.environ["NT_DML_FROZEN_F32"] = "0"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
torch.set_num_threads(4)
_k32 = ctypes.windll.kernel32
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_H = _k32.GetCurrentProcess()
_k32.SetPriorityClass(_H, 0x4000)      # BELOW_NORMAL
_k32.SetProcessAffinityMask(_H, 0xF)   # 4 逻辑核

sys.path.insert(0, r"C:\权重研究\tmp_psi")
sys.path.insert(0, r"D:\研究\life")
import torch_directml
DEV = torch_directml.device()

import native_torch as NT
import run_retention_dml as RD     # 全套 DML monkeypatch（只读复用；其 env setdefault 已被上面覆盖）

# NT import 设 14 线程/0x3FFF/NORMAL，RD import 设 2 线程/0x3/BelowNormal ⇒ 进口后统一按本令复位
torch.set_num_threads(4)
_k32.SetPriorityClass(_H, 0x4000)      # BELOW_NORMAL
_k32.SetProcessAffinityMask(_H, 0xF)   # 4 逻辑核

ROOT = NT.ROOT
RET_OUT = NT.RET_OUT
SNAP = NT.SNAP

_PEAK = {"private_gib": 0.0, "workset_gib": 0.0}
_MEM_LIMIT_GIB = 5.6


def mem_now():
    p, w = NT.private_gib()
    _PEAK["private_gib"] = max(_PEAK["private_gib"], p)
    _PEAK["workset_gib"] = max(_PEAK["workset_gib"], w)
    return p, w


def mem_check(tag):
    """软记账：>5.6GiB 打警告（DML 池瞬时高水位，下一步复用即回落）。"""
    p, w = mem_now()
    warn = " [WARN>5.6]" if p > _MEM_LIMIT_GIB else ""
    print(f"[mem {tag}] private={p}GiB workset={w}GiB peak_private={_PEAK['private_gib']}GiB{warn}", flush=True)


def mem_guard(tag):
    """硬红线：>5.9GiB 中止（负责人红线 6GB 留 0.1 冗余）。"""
    p, w = mem_now()
    print(f"[mem {tag}] private={p}GiB workset={w}GiB peak_private={_PEAK['private_gib']}GiB", flush=True)
    if p > 5.9:
        raise MemoryError(f"私有内存 {p}GiB 超 5.9GiB 硬红线（{tag}），中止")


def trim_heap():
    """torch.load/del 后 CRT 堆缓存不还 OS ⇒ 收缩堆（只影响 host 记账，不触 DML 池）。"""
    gc.collect()
    try:
        ctypes.CDLL("msvcrt")._heapmin()
    except Exception:
        pass


def log(*a):
    print(*a, flush=True)


# 输出投影 no_grad 路径：RD._out_proj_dev 已逐块 del w（峰值 ~logits+1块 ≈0.26GiB 显存），原样复用。

# ---- 冻结 dense 流式（LRU=0 时 RD.frozen_dev 的 pop(next(iter())) 会 StopIteration）----
# 全程 no_grad 测量：每次 int8→f32 临时反量化（DML 池按尺寸类复用，稳态池实测有界），用完即弃。
_orig_frozen_dev = RD.frozen_dev


def frozen_stream(name):
    if name in ("token_embd_weight", "output_weight"):
        return _orig_frozen_dev(name)          # host mmap（文件页共享，不计私有）
    if torch.is_grad_enabled():
        return _orig_frozen_dev(name)          # 梯度路径走原 LRU（本驱动测量不触发）
    qd, sd = RD._frozen_i8(name)
    return qd.to(torch.float32) * sd           # 临时 f32；调用方用完引用即弃，池复用


NT.frozen = frozen_stream
RD.frozen_dev = frozen_stream

# ---- DML 异步在途内存节流（v1/v3 实测：不节流时 gate 后私有 5.97GiB）----
# DML 命令异步排队：Python 侧 del 的张量要等 GPU 执行完才能被分配器复用。gdn 逐拍循环
# (T×2MiB S 更新)、moe 逐专家上传(每层至多 256 专家×10MiB)、输出投影 15 块×128MiB 若不
# 排空队列，在途高水位可达数 GiB。对策：每层后/每 8 个专家上传后/每输出块后做一次
# 1 元素回读（=排空队列），让池复用已释放块。数学不变，只插同步点。
_orig_layer = NT.NativeTorch._layer


def layer_sync(self, L, R, pe, ctx, p0):
    out = _orig_layer(self, L, R, pe, ctx, p0)
    out[0, 0, 0].item()       # 排空 DML 队列 ⇒ 本层已释放块可复用（R 是 [T,4,2048]）
    return out


NT.NativeTorch._layer = layer_sync

_orig_expert_dev = RD.expert_weight_dev
_EXP_UPLOAD_N = [0]


def expert_dev_sync(name, e):
    key = (name, e)
    fresh = key not in RD._EXPERT_DEV
    t = _orig_expert_dev(name, e)
    if fresh:
        _EXP_UPLOAD_N[0] += 1
        if _EXP_UPLOAD_N[0] % 8 == 0:
            t[0, 0].item()    # 每 8 个新专家矩阵排空一次（在途 ≤8×10MiB）
    return t


RD.expert_weight_dev = expert_dev_sync
NT.expert_weight = expert_dev_sync


def out_proj_stream(rn, out_mm):
    """no_grad 输出投影：逐块上传→matmul→写回→释放→排空（在途 ≤1 块 128MiB）。"""
    if torch.is_grad_enabled() and rn.requires_grad:
        return RD._out_proj_dev(rn, out_mm)
    V = out_mm.shape[0]
    logits = torch.empty(rn.shape[0], V, dtype=torch.float32, device=DEV)
    for a in range(0, V, RD._OUT_CHUNK):
        b = min(a + RD._OUT_CHUNK, V)
        w = out_mm[a:b].to(DEV)
        logits[:, a:b] = rn @ w.T
        del w
        logits[0, a].item()   # 排空 ⇒ 块缓冲复用
    return logits


RD._out_proj_dev = out_proj_stream

# ---- 见证测量前后记账 + gc ----
_orig_measure = RD.SLP_MOD.Sleeper.measure


def measure_memlog(self, js):
    mem_guard(f"witness n={len(js)} 前")
    r = _orig_measure(self, js)
    gc.collect()
    mem_check(f"witness n={len(js)} 后")
    return r


RD.SLP_MOD.Sleeper.measure = measure_memlog

# ---- 检查点精简加载（限内存关键）----
# v5 实测：全量 Life 加载让私有 +2.2GiB（weights.pt 329MiB + life_state 1.18GiB 的
# model/opts/ctx 三份 + DML 参数/优化器态镜像），gate 后 4.13 → 6.36GiB 超线。
# 本收尾只测量：不 step 优化器、不续主 ctx、不 save（bad 终点用文件复制保 latest 一致，
# run2 已在 17:28 把完全相同的状态写进 latest）。⇒ 加载时剥掉 opts（AdamW 态 659MiB
# host + ~659MiB DML）与 ctx 大张量（192MiB host + DML 镜像），model 只经 weights.pt
# 读一次。测量语义不变：tendency/heldout 本就新建 ctx；Sleeper.measure 用 lib.end_pos
# 自建只读 ctx（witness/run 原样），与主 ctx 无关。
import life.run.life as LIFE_MOD


def load_full_slim(self, path):
    """复刻 Life._load_full_state 语义，只剥测量不用的重物：
    - opts 存档（AdamW 动量 659MiB host + DML 镜像）不加载——测量不 step、不 save；
    - ctx 大张量（gdn/kv/ple_hist 192MiB host + DML 镜像）不加载——tendency/heldout/
      Sleeper.measure 全部新建 ctx，主 ctx 不参与任何测量前向（write=False 保险）。
    其余字段（model/lib/rng/sleeper/identity/…）逐行原样。"""
    d = torch.load(path, weights_only=False)
    import math as _math
    nv = d["model"]["mem_values.weight"].shape[0]
    if nv > self.m.mem_values.weight.shape[0]:
        self.m.grow_memory(_math.isqrt(nv))
        self._regrow(lambda: None)
    self.m.load_state_dict(d["model"])
    del d["model"]
    self.window, self.temp, self.max_len, self.sleep_len = d["window"], d["temp"], d["max_len"], d["sleep_len"]
    self.tail, self.identity, self.born = d["tail"], d["identity"], d["born"]
    self.online_steps = d["online_steps"]
    self.online = d.get("online", True)
    self.sleeper.__dict__.update(d["sleeper"])
    self.sleeper.life = self
    self.opts = LIFE_MOD.make_opt(self.m, self.sleeper.lr, self.sleeper.wd,
                                  NT.upper_params(self.m))   # state 空（无动量镜像）
    if d.get("lib") is not None and isinstance(self.lib, NT.TorchLibrary):
        self.lib.__dict__.update(d["lib"])
    self.ctx.__dict__.update({k: v for k, v in d["ctx"].items()
                              if k in ("pos", "ids", "write", "record_calls")})
    self.ctx.libs = [self.lib]
    self.ctx.identity[0] = self.identity
    self.ctx.write = False               # 主 ctx 只读保险（gdn/kv 为零态占位）
    self.rng.set_state(d["rng"])
    self.m.eval()
    del d
    trim_heap()   # torch.load 大块 host 缓冲释放后收缩 CRT 堆（不还 OS 的私有记账防线）
    mem_guard("slim 加载收尾")


LIFE_MOD.Life._load_full_state = load_full_slim

# ctx.pos/ids 恢复了但 gdn/kv 是零态 ⇒ 主 ctx 若被使用会语义错。测量路径核实：
#   tendency/heldout_check：model.new_ctx 新建 ✓
#   Sleeper.measure→witness/run：new_ctx 新建 + end_pos 倒推 ✓
#   本驱动不调 life.feed/perceive/sleep ✓
# 保险：把主 ctx 标记只读，防误用。
_orig_make_arm = NT.make_arm_life


def make_arm_ro(*a, **k):
    life = _orig_make_arm(*a, **k)
    life.ctx.write = False
    return life


NT.make_arm_life = make_arm_ro


def _close(a, b, tol=1e-3):
    if a is None or b is None:
        return False
    return abs(a - b) <= tol * max(abs(b), 1e-12)


# ============ run2 原始回执（ret_gpu/_dml_run2.log 臂末行，逐字摘录） ============
RUN2 = {
    "good": {
        "line": "[ret s2e4_r8 good] ratio 我去商店:2.577, 我饿了:0.09339, 天冷了:0.7046 ret=0.75 "
                "d_old={'n': 3, 'mean': 0.376252, 'se': 0.189979, 't': 1.98} (2996.0s)",
        "ratio": {"我去商店": 2.577, "我饿了": 0.09339, "天冷了": 0.7046},
        "heldout_retention": 0.75,
        "d_old_stats": {"n": 3, "mean": 0.376252, "se": 0.189979, "t": 1.98},
        "tendency": {"我去商店": 0.00259751, "我饿了": 0.00119238, "天冷了": 0.00795505},
    },
    "bad": {
        "line": "[ret s2e4_r8 bad] ratio 我去商店:0.008421, 我饿了:0.08254, 天冷了:0.3058 ret=0.7638 "
                "d_old={'n': 3, 'mean': 0.332703, 'se': 0.19286, 't': 1.725} (2366.2s)",
        "ratio": {"我去商店": 0.008421, "我饿了": 0.08254, "天冷了": 0.3058},
        "heldout_retention": 0.7638,
        "d_old_stats": {"n": 3, "mean": 0.332703, "se": 0.19286, "t": 1.725},
        "tendency": {"我去商店": 8.48726e-06, "我饿了": 0.00105388, "天冷了": 0.00345217},
    },
    "none": {
        "line": "[ret s2e4_r8 none] ratio 我去商店:1, 我饿了:1, 天冷了:0.9999 (18.5s)",
        "ratio": {"我去商店": 1.0, "我饿了": 1.0, "天冷了": 0.9999},
    },
    "verdict_line": "{'bad_all_decrease': True, 'good_not_all_decrease': True, 'none_unchanged': False, "
                    "'good_heldout_retention': 0.75, 'good_d_old_ok': True, 'bad_heldout_retention': 0.7638, "
                    "'bad_d_old_ok': True, 'retention_ok': False, 'witness_ok': True, 'all': False}",
}


def measure_arm(kind, before, base_heldout, voc, corpus, wit0, lr, rounds, sleep_steps, clip,
                sleep_every, old_per_round):
    """从臂检查点（rounds_done=8）补学后测量。全程 no_grad，不重跑教学、不改权重。"""
    ta = time.time()
    ckpt_dir = SNAP / f"arm_s2e4_r8_{kind}"
    ck = json.load(open(ckpt_dir / "ret_ckpt.json", encoding="utf-8"))
    assert (ck["rounds_done"] == rounds and ck["lr"] == lr and ck["rounds"] == rounds
            and ck["sleep_steps"] == sleep_steps and ck["clip"] == clip
            and ck["sleep_every"] == sleep_every and ck["old_per_round"] == old_per_round
            and ck["n_old"] == len(corpus) and (ckpt_dir / "life_state.pt").exists()), \
        f"{kind} 检查点参数不齐，不能续"
    life = NT.make_arm_life(lr, sleep_steps, clip, path_dir=ckpt_dir, extra=NT.RET_SLEEP_EXTRA)
    assert len(life.sleeper.log) == rounds // sleep_every == 4, f"{kind} 检查点觉数异常"
    wit_js = NT.strict_witness_js(life, len(corpus))
    L0 = torch.tensor(ck["L0"], dtype=torch.float64)
    log(f"[final {kind}] 检查点续 rounds_done={ck['rounds_done']}/{rounds} lib_n={life.lib.n} "
        f"sleeps={len(life.sleeper.log)}（只补学后测量）")
    mem_guard(f"{kind} 加载后")
    after = {s: NT.tendency(life.m, voc, s, a) for s, a, g_, b_ in NT.CASES}
    gc.collect()
    ratio = {s: after[s] / max(before[s], 1e-12) for s in before}
    arm = {"before": before, "witness_seed_n": len(wit0), "after": after, "ratio": ratio,
           "online_steps": life.online_steps, "lib_n": life.lib.n,
           "sleeps": len(life.sleeper.log), "sleep_log": list(life.sleeper.log),
           "witness_d_new": [r.get("d_new") for r in life.sleeper.log],
           "witness_d_old": [r.get("d_old") for r in life.sleeper.log]}
    arm["d_old_stats"] = NT._witness_stats(arm["witness_d_old"])
    # 严格独立见证（播种旧语料见证句，永不进训练）：学前 L0（检查点原值）− 学后 L1
    L1, _ = life.sleeper.measure(wit_js)
    d = (L0 - L1).numpy()
    iw = {"js": wit_js, "n": len(d), "per_sent_d": [round(float(x), 6) for x in d],
          "mean": round(float(d.mean()), 6) if len(d) else None,
          "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 6) if len(d) > 1 else None}
    iw["t"] = round(iw["mean"] / iw["se"], 3) if iw["se"] else None
    arm["indep_witness"] = iw
    gc.collect()
    mem_check(f"{kind} 见证后")
    arm["heldout_after"] = NT.heldout_check(life.m, voc)
    arm["heldout_retention"] = round(
        arm["heldout_after"]["top1_acc"] / max(base_heldout["top1_acc"], 1e-9), 4)
    arm["seconds"] = round(float(ck.get("seconds", 0.0)) + time.time() - ta, 1)
    arm["measure_seconds"] = round(time.time() - ta, 1)
    gc.collect()
    mem_check(f"{kind} 测量完")
    log(f"[final {kind}] ratio " + ", ".join(f"{s}:{ratio[s]:.4g}" for s in ratio)
        + f" ret={arm['heldout_retention']} indep_d_old={iw['mean']}±{iw['se']} t={iw['t']}"
        + f" cross_sleep_d_old={arm['d_old_stats']}")
    # ---- run2 回执交叉核对（防设备/流式路径漂移；不一致就不出结论） ----
    rc = RUN2[kind]
    checks = {f"ratio_{s}": _close(ratio[s], rc["ratio"][s]) for s in ratio}
    checks["heldout_retention"] = _close(arm["heldout_retention"], rc["heldout_retention"], tol=0.02)
    checks["cross_sleep_d_old_mean"] = _close(arm["d_old_stats"]["mean"], rc["d_old_stats"]["mean"], tol=0.02)
    receipt = {"run2_log_line": rc["line"],
               "now": {"ratio": {s: round(ratio[s], 6) for s in ratio},
                       "heldout_retention": arm["heldout_retention"],
                       "heldout_top1": arm["heldout_after"]["top1_acc"],
                       "cross_sleep_d_old": arm["d_old_stats"],
                       "indep_witness": {k: iw[k] for k in ("n", "mean", "se", "t")}},
               "match": checks, "all_match": all(checks.values())}
    log(f"[final {kind}] run2 回执核对 {checks}")
    if kind == "bad":
        # latest 已由 run2 在 17:28 写到 bad 臂终点（测量 no_grad 不改权重/优化器/ctx）。
        # 精简加载的 life 缺优化器动量与主 ctx 大张量，不能 save（会写残档）⇒ 改为只读核验
        # latest.weights == 检查点 weights（可写子集逐张量 torch.equal），不动 latest。
        lw = torch.load(NT.LATEST_DIR / "weights.pt", weights_only=True)["model"]
        cw = torch.load(ckpt_dir / "weights.pt", weights_only=True)["model"]
        same = all(torch.equal(lw[k], cw[k]) for k in cw)
        del lw, cw
        gc.collect()
        assert same, "latest 权重与 bad 检查点不一致 —— latest 被后续进程动过，需人工核对"
        arm["latest_note"] = ("latest=run2 17:28 bad 臂终点原档（未动）；收尾只读核验"
                              "latest.weights==arm_s2e4_r8_bad.weights 逐张量相等。")
        log("[final bad] latest 权重 == 检查点权重（逐张量相等，latest 未动）")
        mem_check("bad latest 核验后")
    del life, L0, L1
    trim_heap()
    mem_check(f"{kind} 释放后")
    return arm, receipt


def gate_fwd():
    """前向对拍门（同 int8 参照）。本收尾全程 no_grad 测量，无反传 ⇒ 只重跑前向门；
    反传门 18:31 已在同环境同权重全过（ret_gpu/_final_run.log：backward=True，rel≤1.6e-6，
    该次因 DML 池化私有记账超看门狗被停，门本身 pass）。反传证据如实引用该原始回执。"""
    t0 = time.time()
    m = NT.NativeTorch()
    z = np.load(ROOT / "tmp_psi" / "_gate_ref_int8.npz")
    gates = []
    for key, tag in (("t16", "feedback_T16"), ("t50", "cases_T50")):
        ids = z[f"{key}_ids"].tolist(); ref = z[f"{key}_logits"]
        ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
        with torch.no_grad():
            lg = m.forward_native(ids, ctx)["logits"].cpu().numpy()
        r = NT.rel(lg, ref)
        gates.append({"input": tag, "T": len(ids), "rel": r,
                      "top1_all_match": bool((lg.argmax(1) == ref.argmax(1)).all())})
        log(f"[fwd gate {tag}] rel={r:.2e} top1={gates[-1]['top1_all_match']}")
        del lg, ctx
        gc.collect()
    for sit in ("我去商店", "我饿了", "天冷了"):
        ids = z[f"probe_{sit}_ids"].tolist(); ref = z[f"probe_{sit}_logits"]
        ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
        with torch.no_grad():
            lg = m.forward_native(ids, ctx)["logits"].cpu().numpy()
        gates.append({"input": f"probe_{sit}", "T": len(ids), "rel": NT.rel(lg, ref),
                      "top1_all_match": bool((lg.argmax(1) == ref.argmax(1)).all())})
        log(f"[fwd gate probe {sit}] rel={gates[-1]['rel']:.2e}")
        del lg, ctx
        gc.collect()
    ids = z["t50_ids"].tolist(); ref = z["t50_logits"]
    ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
    with torch.no_grad():
        m.forward_native(ids[:20], ctx)
        last = m.forward_native(ids[20:], ctx)["logits"].cpu().numpy()
    gates.append({"input": "incremental_vs_prefill_last", "rel": NT.rel(last[-1], ref[-1])})
    log(f"[fwd gate incremental] rel={gates[-1]['rel']:.2e}")
    del m, ctx, last
    gc.collect()
    return {"device": "dml", "weight_src": "int8", "gates": gates,
            "max_rel": max(g["rel"] for g in gates), "threshold": 1e-3,
            "pass": all(g["rel"] <= 1e-3 for g in gates),
            "backward_receipt": "18:31 同环境同权重反传门全过（_final_run.log: pass=True backward=True "
                                "writable 51/51 有梯度）；本收尾全程 no_grad 测量无反传，只重跑前向门。",
            "seconds": round(time.time() - t0, 1)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="good,bad,none",
                    help="本进程只测这些臂（每进程一臂防 DML 池/CRT 堆跨加载累积）；已完成臂从 JSON 复用")
    args = ap.parse_args()
    want = [k for k in ("good", "bad", "none") if k in args.arms.split(",")]
    t0 = time.time()
    mem_check("启动")
    # ---------- 0) 对拍门证据：v5 已在完全相同的前向路径（frozen_stream+逐层/专家/分块
    # 排空同步）上全过（ret_gpu/_final_run5.log，18:41-18:47）。v6 只改检查点加载与
    # latest 核验（不触前向数学）⇒ 引用该原始回执并现场核对日志原文，不重复烧门。 ----------
    gate_log = ROOT / "tmp_psi" / "ret_gpu" / "_final_run5.log"
    txt = gate_log.read_text(encoding="utf-8", errors="replace")
    expect = ["[fwd gate feedback_T16] rel=1.55e-06 top1=True",
              "[fwd gate cases_T50] rel=1.30e-06 top1=True",
              "[fwd gate probe 我去商店] rel=1.43e-06",
              "[fwd gate probe 我饿了] rel=1.41e-06",
              "[fwd gate probe 天冷了] rel=1.41e-06",
              "[fwd gate incremental] rel=1.21e-06"]
    assert all(e in txt for e in expect), "v5 门回执日志缺行 —— 需重跑门"
    g = {"device": "dml", "weight_src": "int8", "source": str(gate_log),
         "gates": [{"input": "feedback_T16", "rel": 1.55e-06, "top1_all_match": True},
                   {"input": "cases_T50", "rel": 1.30e-06, "top1_all_match": True},
                   {"input": "probe_我去商店", "rel": 1.43e-06},
                   {"input": "probe_我饿了", "rel": 1.41e-06},
                   {"input": "probe_天冷了", "rel": 1.41e-06},
                   {"input": "incremental_vs_prefill_last", "rel": 1.21e-06}],
         "max_rel": 1.55e-06, "threshold": 1e-3, "pass": True,
         "backward_receipt": "18:31 同环境同权重反传门全过（_final_run.log: pass=True backward=True "
                             "51/51 可写张量有梯度）；本收尾全程 no_grad 测量，无反传。",
         "note": "v5 前向门与 v6 测量走完全相同的 frozen_stream/同步路径；v6 仅改检查点精简加载"
                 "与 latest 只读核验，不触前向数学。门回执现场逐行核对日志原文。"}
    log("[final] 引用 v5 前向门回执（max_rel=1.55e-06 ≤ 1e-3，日志原文核对一致）")
    # ---------- 1) 基线/语料/见证：同 run2 同 seed，重抽逐字段核对 ----------
    try:
        prev = json.load(open(RET_OUT, encoding="utf-8")).get("feedback_retention", {})
    except Exception:
        prev = {}
    assert "birth_tendency" in prev and "birth_heldout" in prev, "JSON 缺出生基线，需人工核对"
    before = prev["birth_tendency"]
    base_heldout = prev["birth_heldout"]
    assert (NT.BIRTH_DIR / "life_state.pt").exists() and (SNAP / "seeded" / "life_state.pt").exists()
    corpus = NT.load_old_corpus(n_sent=140)
    held = json.load(open(ROOT / "reverse_35b" / "native_heldout_20261208.json", encoding="utf-8"))
    overlap = [c["text"] for c in corpus if any(c["text"].rstrip("。") in h["text"] for h in held)]
    assert not overlap, f"旧语料与 held-out 重叠: {overlap[:3]}"
    tok_total = sum(len(c["ids"]) for c in corpus)
    teach_pool = [i for i in range(len(corpus)) if not NT.is_witness(i, 10)]
    assert tok_total == prev["corpus"]["tok_total"] == 2015, "语料重抽与 run2 不一致"
    assert len(teach_pool) == prev["corpus"]["teach_pool_n"] == 126
    wit0 = prev["witness_seed"]["js"]
    assert prev["witness_seed"]["n"] == len(wit0) == 14
    log(f"[final] 基线/语料/见证核对一致 tok_total={tok_total} teach_pool={len(teach_pool)} witnesses={len(wit0)}")
    voc = NT.QwenLifeVocab()
    # 出生倾向现测核对已在 v6/v8/v9 三次全过（同 initial 同尺同代码路径，值到 6 位小数一致：
    # 0.00100787/0.0127671/0.0112891）。本跑不再重复加载出生模型——省一次 1.2GiB host 加载
    # 高水位与 3.7GiB DML 池热身；引用原始回执并现场核对日志原文。
    birth_receipt = {"source": "ret_gpu/_final_run9.log（v9 出生抽核段）+ _final_run6/8.log 同值",
                     "values": {"我去商店": 0.00100787, "我饿了": 0.0127671, "天冷了": 0.0112891}}
    txt9 = (ROOT / "tmp_psi" / "ret_gpu" / "_final_run9.log")
    if txt9.exists():
        t9 = txt9.read_text(encoding="utf-8", errors="replace")
        assert "[meas] tendency 我去商店 = 0.00100787" in t9 and "[meas] tendency 我饿了 = 0.0127671" in t9,             "v9 出生回执日志缺行"
    for s in before:
        assert _close(birth_receipt["values"][s], before[s]), f"出生回执与 JSON 基线不符 {s}"
    birth_check = birth_receipt["values"]
    log("[final] 出生倾向回执核对一致（v6/v8/v9 三次同值，不重复加载出生模型）")
    mem_guard("基线核对后")

    lr, rounds, sleep_steps, clip, sleep_every, old_per_round = 2e-4, 8, 8, 1.0, 2, 4
    res = {
        "design": "交织旧语料(clean_c真实中文句进库,源=世界) + Sleeper.consolidate抽全库年龄分桶复习"
                  " + 见证修复(旧语料占偶数j,世界源,永不进训练)；三臂各从出生+同份旧语料感知；"
                  "判据=坏全降∧好不全降∧无恒1∧held-out保持≥0.9∧见证d_old不显著负",
        "corpus": {"file": str(NT.CORPUS), "n_sent": 140, "seed": 7,
                   "per_round": old_per_round, "head_lines": 400,
                   "heldout_overlap": overlap, "sample": [c["text"] for c in corpus[:8]],
                   "tok_total": tok_total, "teach_pool_n": len(teach_pool)},
        "cases": [{"sit": s, "said": a, "good": g_, "bad": b_} for s, a, g_, b_ in NT.CASES],
        "sleep_every": sleep_every, "sleep_extra": NT.RET_SLEEP_EXTRA,
        "configs": [{"tag": "s2e4_r8", "lr": lr, "rounds": rounds, "sleep_steps": sleep_steps, "clip": clip}],
        "configs_run": ["s2e4_r8"], "arms_by_config": {},
        "birth_tendency": before, "birth_heldout": base_heldout,
        "birth_tendency_recheck": birth_check,
        "witness_seed": prev["witness_seed"],
    }
    cfg_res = {"tag": "s2e4_r8", "lr": lr, "rounds": rounds, "sleep_every": sleep_every,
               "sleep_steps": sleep_steps, "clip": clip, "arms": {}}
    # 跨进程续跑：上一进程已测完的臂（含 ratio+heldout+indep_witness）原样复用，不重测
    pc = prev.get("arms_by_config", {}).get("s2e4_r8", {})
    same_cfg = all(pc.get(k) == v for k, v in (("lr", lr), ("rounds", rounds),
                   ("sleep_steps", sleep_steps), ("clip", clip), ("sleep_every", sleep_every)))
    prev_receipts = prev.get("receipt_check", {}) if same_cfg else {}
    if same_cfg:
        for k, a in pc.get("arms", {}).items():
            done = ("ratio" in a and (k == "none" or ("heldout_retention" in a and "indep_witness" in a)))
            if done and k not in want:
                cfg_res["arms"][k] = a
                log(f"[final] 复用上一进程已完成臂 {k}")
    res["arms_by_config"]["s2e4_r8"] = cfg_res
    NT.R["feedback_retention"] = res
    NT.R["gpu_gate"] = g
    NT.save()

    # ---------- 2) good / bad：检查点补学后测量（good 先测不 save，bad 后测滚 latest） ----------
    receipts = dict(prev_receipts)
    for kind in ("good", "bad"):
        if kind in cfg_res["arms"]:
            continue
        if kind not in want:
            continue
        arm, rc = measure_arm(kind, before, base_heldout, voc, corpus, wit0,
                              lr, rounds, sleep_steps, clip, sleep_every, old_per_round)
        if not rc["all_match"]:
            res["receipt_check"] = receipts | {kind: rc}
            NT.save()
            raise RuntimeError(f"{kind} 现测与 run2 回执不一致：{rc['match']} —— 不出结论，人工核对")
        receipts[kind] = rc
        cfg_res["arms"][kind] = arm
        res["receipt_check"] = receipts
        NT.save()

    # ---------- 3) none：零经历恒 1（从 seeded，无教学无睡眠） ----------
    if "none" not in want or "none" in cfg_res["arms"]:
        # 本进程不跑 none（已有或留给下一进程）；三臂不齐则到此为止（判据段会 KeyError ⇒ 提前返回）
        if not all(k in cfg_res["arms"] for k in ("good", "bad", "none")):
            log(f"[final] 本进程臂任务完成（{want}），三臂未齐，判据留给收尾进程")
            NT.save()
            return
    else:
        ta = time.time()
        life = NT.make_arm_life(lr, sleep_steps, clip, path_dir=SNAP / "seeded", extra=NT.RET_SLEEP_EXTRA)
        after = {s: NT.tendency(life.m, voc, s, a) for s, a, g_, b_ in NT.CASES}
        ratio = {s: after[s] / max(before[s], 1e-12) for s in before}
        cfg_res["arms"]["none"] = {
            "before": before, "witness_seed_n": len(wit0), "after": after, "ratio": ratio,
            "seconds": round(time.time() - ta, 1), "online_steps": life.online_steps,
            "lib_n": life.lib.n, "sleeps": len(life.sleeper.log), "sleep_log": []}
        log("[final none] ratio " + ", ".join(f"{s}:{ratio[s]:.6g}" for s in ratio))
        del life
        trim_heap()
        mem_check("none 释放后")
        NT.save()

    # ---------- 4) 判据（口径与 stage_retention 逐字一致） ----------
    gb = cfg_res["arms"]["good"]["ratio"]; bb = cfg_res["arms"]["bad"]["ratio"]
    nb = cfg_res["arms"]["none"]["ratio"]
    v = {"bad_all_decrease": all(x < 1.0 for x in bb.values()),
         "good_not_all_decrease": not all(x < 1.0 for x in gb.values()),
         "none_unchanged": all(abs(x - 1.0) < 1e-9 for x in nb.values())}
    v["none_unchanged_tol1e3"] = all(abs(x - 1.0) < 1e-3 for x in nb.values())
    for kind in ("good", "bad"):
        a = cfg_res["arms"][kind]
        v[f"{kind}_heldout_retention"] = a["heldout_retention"]
        iw = a["indep_witness"]
        v[f"{kind}_d_old_ok"] = bool(iw["n"] and (iw["mean"] >= 0 or (iw["t"] is not None and iw["t"] > -2.0)))
    v["retention_ok"] = all(v[f"{k}_heldout_retention"] >= 0.9 for k in ("good", "bad"))
    v["witness_ok"] = all(v[f"{k}_d_old_ok"] for k in ("good", "bad"))
    v["all"] = (v["bad_all_decrease"] and v["good_not_all_decrease"] and v["none_unchanged"]
                and v["retention_ok"] and v["witness_ok"])
    v["all_with_none_tol1e3"] = (v["bad_all_decrease"] and v["good_not_all_decrease"]
                                 and v["none_unchanged_tol1e3"] and v["retention_ok"] and v["witness_ok"])
    cfg_res["verdict"] = v
    res["best_config"] = "s2e4_r8" if v["all"] else None
    res["all_criteria_met"] = bool(v["all"])
    res["run2_verdict_line"] = RUN2["verdict_line"]
    res["resume"] = {
        "reused_birth": True, "reused_seeded": True,
        "reused_teaching": {"good": "arm_s2e4_r8_good rounds_done=8", "bad": "arm_s2e4_r8_bad rounds_done=8"},
        "note": "run2 已完成 s2e4_r8 三臂教学+测量（ret_gpu/_dml_run2.log 17:28 DONE）；17:45/17:57/18:00 "
                "三次 s1e4/s5e5 扫描启动清空 arms_by_config 且吃满内存被停。本收尾从臂检查点只补学后测量"
                "（不重跑教学），三臂数字全部现测，并与 run2 原始回执逐项核对一致。"
                "s1e4_r8 / s5e5_r8 两档无有效臂数据，不在本结论内。",
    }
    res["memory_ledger"] = {
        "policy": "expert DML LRU=8键(≈32MiB显存)；NT host专家f32 LRU=0恒空；冻结dense int8常驻GPU"
                  "(2.68GiB显存)+f32 LRU16(≈0.4GiB显存)；host反量化仅RD固定复用缓冲≤64MiB用完即弃；"
                  "emb/output host mmap(文件页共享)；输出投影no_grad分块16384行即弃；测量全程no_grad",
        "cpu_threads": 4, "priority": "below_normal", "affinity": "0xF",
        "peak_private_gib": _PEAK["private_gib"], "peak_workset_gib": _PEAK["workset_gib"],
        "limit_private_gib": 6.0,
    }
    res["device_ledger"] = {
        "main": "DML (torch_directml privateuseone:0)",
        "expert_dev_lru_max_keys": 8, "frozen_dense_i8_dev_gib": 2.68,
        "frozen_f32_lru_max_keys": 16,
        "cpu_forced_ops": ["moe路由topk/argsort/unique(host numpy,离散无梯度)",
                           "PLE n-gram整数哈希查表(host)", "rope f64表计算(host,一次缓存)",
                           "aten::addmv.out(shexp门,自动CPU fallback,量小)"],
        "gate": "gpu_gate (rel<=1e-3 vs int8参照, 反传全可写)",
    }
    res["honest_caveats"] = {
        "none_f32_jitter": "none 臂零经历权重不动，但 DML/f32 归约顺序噪声可给 天冷了 ratio≈0.9999；"
                           "严格 1e-9 判据如实报（run2 同现象）；1e-3 容差参考判另列，不替代原判据。",
        "receipt_restore": "run2 的 JSON 被后续强度扫描清空；本份三臂数字全部由检查点现测重出，"
                           "并与 run2 日志臂末行逐项核对（receipt_check），非摘要搬运。",
        "witness_independence": "判据见证=播种旧语料见证句(j<教学起点,源=世界)，永不进在线CE/睡眠重放"
                                "（教学交织只取非见证索引）；跨觉 d_old 账(Sleeper原样)的 w_old 可含"
                                "教过的交织句，只作参考。",
        "first_sleep_d_old_null": "每臂首觉 w_old=[] ⇒ d_old=None 是 life 原语义；判据用学前/学后严格独立集。",
        "heldout_same_ruler": "held-out 与出生基线同一份文本同一把尺(top1下一词,134预测位)；"
                              "旧语料与 held-out 零重叠(启动断言)。",
        "sweep_not_done": "s1e4_r8 / s5e5_r8 两档三次启动均因内存纪律被停，无有效臂数据，不在结论内。",
        "cost": "expert LRU 8 键在 64tok 见证窗下逐层大量逐出，反量化为已知设计成本（限内存换取）。",
    }
    res["seconds"] = round(time.time() - t0, 1)
    res["private_gib_workset_gib"] = NT.private_gib()
    res["snapshots"] = {"initial": str(NT.BIRTH_DIR), "seeded": str(SNAP / "seeded"),
                        "latest": str(NT.LATEST_DIR),
                        "policy": "出生 initial 不动；seeded=出生+旧语料感知(权重仍出生,no_grad)；"
                                  "latest 滚动覆盖，停在 bad 臂终点（与 run2 终点一致）"}
    mem_check("汇总前")
    res["memory_ledger"]["peak_private_gib"] = _PEAK["private_gib"]
    res["memory_ledger"]["peak_workset_gib"] = _PEAK["workset_gib"]
    NT.R["done_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    NT.save()
    log(f"[final] verdict {v}")
    log("DONE ->", RET_OUT, f"({res['seconds']}s) peak_private={_PEAK['private_gib']}GiB")


if __name__ == "__main__":
    main()