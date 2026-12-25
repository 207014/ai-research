# -*- coding: utf-8 -*-
"""47号步骤6：原生编译整链 × life 连续生命运行时（集成，不重造整链、不改 life 源码）。

身体：native_full.NativeChain（已验：held-out top1 0.5039、增量vs整段 rel 1.4e-6）。
     911 张量纯 mmap 只读（FAST=1 f32 自洽，USE_Q8=0），本文件不写任何 .npy 源权重。
活着的机制（对照 D:\\研究\\life 的 life.py/sleep.py 搬公式，只读参考）：
  tick(text_or_ids)  逐拍增量：新 token 进同一条连续上下文（GDN S/conv、attn KV、PLE conv
                     历史、四流 R 逐层即时算），返回下一词 logits。跨 tick 不断。
  perceive/learn     经历进库（LifeLib：TorchLibrary 的 token 字段最小对应，只加不删）；
                     世界真值来源才当学习目标（life.py 的来源规则：自己说的只当上下文）。
  sleep              年龄分桶重放（life.py pick_replay 同式）+ 见证句学前学后记账
                     （sleep.py consolidate 同式）；重放走同一条前向写律。
  学习通道           编译身体没有 life 的 PKM 值表/稠密θ，唯一可写的"值行"是 GDN 快权重 S
                     （delta 写、无反传、exp(gate) 遗忘——life 四通道里的快权重通道）。
                     在线/睡眠/反馈共用同一条写律，无独立优化器。与 s2 已验配方（全参数
                     AdamW+SparseAdam）的差异如实记录，反馈是否足以改变倾向由 C 验回答。
  快照               负责人口径（12-08 更正）：只存两份——
                     writable_initial.npz（出生，一份，D:\\权重研究_dump\\birth_backup_20261208\\）
                     writable_latest.npz（滚动覆盖，同目录）。回滚=回出生或回 latest。
                     快照含全部可写层（S/conv/KV/PLE 历史/位置/ids/nll 账）+ 库 + tick 计数 + rng。
                     轨迹对照用"出生 vs latest"两点。911 只读权重不入快照（出生清单已有）。

冒烟入口：python -I -X utf8 native_life.py [--stage smoke|feedback|all]
结果写 C:\\权重研究\\reverse_35b\\native_life_smoke.json（分阶段落盘，可续跑）。
CPU numpy 18 线程（90% 纪律），正常优先级。私有内存预算 <8GB。
"""
import os, sys, json, time, math, ctypes, gc

os.environ["USE_Q8"] = "0"
os.environ["FAST"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "18"
os.environ["OMP_NUM_THREADS"] = "18"
os.environ["MKL_NUM_THREADS"] = "18"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, r"C:\权重研究\tmp_psi")
from pathlib import Path
import numpy as np
import native_full as nf
from tokenizers import Tokenizer

ROOT = Path(r"C:\权重研究")
BIRTH = Path(r"D:\权重研究_dump\birth_backup_20261208")
OUT = ROOT / "reverse_35b" / "native_life_smoke.json"
TOK = r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json"

# ---- 90% 纪律：18 线程、正常优先级、18 核亲和 ----
_k32 = ctypes.windll.kernel32
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_HPROC = _k32.GetCurrentProcess()
_k32.SetPriorityClass(_HPROC, 0x20)          # NORMAL_PRIORITY_CLASS
_k32.SetProcessAffinityMask(_HPROC, 0x3FFFF)  # 18/20 逻辑核


def private_gib():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    h = ctypes.c_void_p(_k32.GetCurrentProcess())
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(p), p.cb)
    return round(p.PrivateUsage / 2**30, 3), round(p.WorkingSetSize / 2**30, 3)


def _lse_nll(lg, ids):
    """逐位置下一词 NLL：lg[t] 预测 ids[t+1]。lg [T,V]（float64）。返回长 T-1。"""
    lg = lg.astype(np.float64)
    lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
    return lse[:-1] - lg[np.arange(len(ids) - 1), ids[1:]]


# ---- life 库（TorchLibrary 的 token 字段最小对应：只加不删，字段同名同义）----
# 本运行时的学习目标是 token 不是卡检索，不需要卡/内容向量；保留 source/sal/level/
# end_pos/nxt 使 pick_replay 的年龄分桶与显著度加权公式可以逐条照搬。
SRC_WORLD, SRC_SELF, SRC_RESULT, SRC_THOUGHT = 0, 1, 2, 3
WORLD_SOURCES = {SRC_WORLD, SRC_RESULT}          # life/sleep.py: 外感/后果才当学习目标
WIT_MUL = 2654435761


def is_witness(j, mod=10):
    return ((j * WIT_MUL) & 0xFFFFFFFF) % mod == 0


class LifeLib:
    def __init__(self):
        self.tokens, self.end_pos, self.source, self.sal, self.level, self.nxt = [], [], [], [], [], []
        self.start_pos = []
        self._last = {}

    @property
    def n(self):
        return len(self.tokens)

    def append(self, tokens, start_pos, end_pos, source, sal=0, level=0):
        assert not self.end_pos or end_pos >= self.end_pos[-1], "end_pos 必须不减"
        i = self.n
        self.tokens.append(list(tokens)); self.start_pos.append(int(start_pos))
        self.end_pos.append(int(end_pos))
        self.source.append(int(source)); self.sal.append(int(sal)); self.level.append(int(level))
        self.nxt.append(-1)
        if level in self._last:
            self.nxt[self._last[level]] = i
        self._last[level] = i
        return i

    def to_dict(self):
        return {"tokens": self.tokens, "start_pos": self.start_pos, "end_pos": self.end_pos,
                "source": self.source, "sal": self.sal, "level": self.level, "nxt": self.nxt}

    def load_dict(self, d):
        self.tokens, self.start_pos, self.end_pos = d["tokens"], d["start_pos"], d["end_pos"]
        self.source, self.sal, self.level, self.nxt = d["source"], d["sal"], d["level"], d["nxt"]
        self._last = {}
        for i, lv in enumerate(self.level):
            self._last[lv] = i


class ContinuousLife:
    """一条命：native_full.NativeChain 的连续上下文 + life 的经历库/睡眠/写律。

    可写层 = chain.st（S/conv/K/V/ple_hist/n）+ chain.ids + nll_hist + lib + 计数 + rng。
    只读层 = 全部 mmap 权重（nf.load 只缓存 mmap 句柄）。
    """

    def __init__(self, seed=0, snap_dir=None):
        self.tk = Tokenizer.from_file(TOK)
        self.chain = nf.NativeChain()
        self.lib = LifeLib()
        self.ticks = 0
        self.online_steps = 0
        self.sleeps = 0
        self.rng = np.random.RandomState(seed)
        self.seed = seed
        self.snap_dir = Path(snap_dir) if snap_dir else BIRTH
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_log = []
        self.last_logits = None
        # 逐拍 nll 账：nll_hist[i] = 位置 i 对 ids[i+1] 的 NLL，由当拍 logits 直接结算
        # （整链无层39裁剪 ⇒ 每位置行皆有效，native_behavior_verify 已验）。
        # 见证/倾向度量从此账读，不重算前向。末位 None=下一词尚未到达。
        self.nll_hist = []

    # ---------- 基础 ----------
    def encode(self, s):
        return self.tk.encode(s, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tk.decode([int(i) for i in ids])

    def feed(self, text_or_ids):
        """把新 token 增量喂入同一条连续上下文，返回逐位置下一词 logits [T,V]。
        复用 NativeChain 的增量状态（GDN S/conv、attn KV、PLE conv 历史），不重算历史。"""
        ids = self.encode(text_or_ids) if isinstance(text_or_ids, str) else [int(i) for i in text_or_ids]
        if not ids:
            return self.last_logits
        # 结算上一段末位的预测：真实下一词现在到达（life 的"收到下一次输入时修正预测"）
        if self.nll_hist and self.nll_hist[-1] is None and self.last_logits is not None:
            row = self.last_logits[-1].astype(np.float64)
            lse = np.log(np.exp(row - row.max()).sum()) + row.max()
            self.nll_hist[-1] = float(lse - row[ids[0]])
        lg = self.chain._run(ids).astype(np.float64)   # f64 容器：nll/softmax 不再溢出
        if len(ids) > 1:
            self.nll_hist.extend(_lse_nll(lg, ids).tolist())
        self.nll_hist.append(None)
        self.last_logits = lg
        return lg

    def tick(self, text_or_ids, source=SRC_WORLD):
        """一拍：内容进连续上下文并进库（世界经历史书）。简化：先只做"说"，
        mode 选择（说/想/静）未接——如实记录。"""
        ids = self.encode(text_or_ids) if isinstance(text_or_ids, str) else [int(i) for i in text_or_ids]
        start = self.chain.st["n"]
        lg = self.feed(ids)
        self.lib.append(ids, start, self.chain.st["n"], source)
        self.ticks += 1
        return lg

    def generate(self, n_new=24, stop_texts=("\n", "用户：", "助手：", "结果："), temperature=0.0):
        """从当前 logits 续写（只做"说"）。生成 token 进上下文并进库为自身来源。
        stop_texts 是轮界协议（冒烟取换行=轮界）。命中即停：标记 token 不喂入、不入库、
        不留在输出里。已知边界（如实）：BPE 可把标记与正文合成一个 token（如"。用户"），
        整 token 被拦时正文尾字随之丢失；不拆 token（拆了要重编码，改变逐拍路径）。"""
        lg = self.last_logits
        assert lg is not None, "先 tick/feed 再 generate"
        start = self.chain.st["n"]
        out = []
        cur = int(lg[-1].argmax()) if temperature <= 0 else self._sample(lg[-1], temperature)
        for _ in range(n_new):
            txt = self.decode(out + [cur])
            if any(s in txt for s in stop_texts):
                break
            out.append(cur)
            lg1 = self.feed([cur])
            cur = int(lg1.argmax()) if temperature <= 0 else self._sample(lg1, temperature)
        if out:
            self.lib.append(out, start, self.chain.st["n"], SRC_SELF)
        return self.decode(out), out

    def _sample(self, logits, temperature):
        p = np.exp((logits - logits.max()) / temperature)
        p /= p.sum()
        return int(self.rng.choice(len(p), p=p))

    # ---------- 学习：delta 快权重（唯一可写值行），无独立优化器 ----------
    def learn(self, text_or_ids, source=SRC_RESULT):
        """在线学习入口（life.perceive 的对应）：经历进库 + 走一遍前向。
        编译身体的写律 = gdn_forward_st 内 delta=(v-Sᵀk)·beta 的快权重更新（无反传）。
        与 life 的差异（如实）：因果递推对全部经过 token 更新 S，无法像 CE mask 那样
        只在目标位写；来源标记只决定它是否进重放候选（自己说的不当复习目标）。"""
        lg = self.tick(text_or_ids, source=source)
        self.online_steps += 1
        return lg

    # ---------- 睡眠 ----------
    def pick_replay(self, n, sources=WORLD_SOURCES):
        """life.py pick_replay 同式：候选→log2 年龄分桶→桶随机序→桶内 sal+1 加权抽 1。"""
        lib, now = self.lib, self.chain.st["n"]
        N = lib.n
        if N == 0:
            return []
        cand = np.unique(self.rng.randint(0, N, size=min(N, 256)))
        by = {}
        for j in cand:
            if lib.level[j] != 0 or lib.source[j] == SRC_THOUGHT or lib.source[j] not in sources:
                continue
            by.setdefault(int(math.log2(now - lib.end_pos[j] + 1)), []).append(int(j))
        picks = []
        buckets = sorted(by, key=lambda _: self.rng.rand())
        for b in buckets[:n]:
            js = by[b]
            w = np.array([lib.sal[j] + 1.0 for j in js]); w /= w.sum()
            picks.append(js[int(self.rng.choice(len(js), p=w))])
        return picks

    def entry_nll(self, j):
        """库条目 j 的逐拍 NLL 均值（当初真实经过时的账；None=下一词未达，剔除）。"""
        a, b = self.lib.start_pos[j], self.lib.end_pos[j]
        vals = [v for v in self.nll_hist[a:b - 1] if v is not None]
        return float(np.mean(vals)) if vals else None

    def nll_transferred(self, tokens):
        """同一把尺子（sleep 见证与反馈倾向共用）：临时链带当前递归状态（S/conv/ple_hist），
        KV/ids 清空——量快权重对新情境的迁移，排除 episodic 抄袭（life 的 Sleeper.run
        用独立只读 ctx 量见证，同精神）。不动生活状态。"""
        ch = nf.NativeChain()
        st, src = ch.st, self.chain.st
        for L in nf.GDN:
            st["S"][L] = src["S"][L].copy()
            st["conv"][L] = src["conv"][L].copy()
        st["ple_hist"] = src["ple_hist"].copy()
        lg = ch.prefill(list(tokens)).astype(np.float64)
        nll = _lse_nll(lg, list(tokens))
        del ch
        gc.collect()
        return float(nll.mean()) if len(nll) else None

    def sleep(self, n_replay=3):
        """一觉（life.sleep + Sleeper.consolidate 的最小对应）：
        1) 见证句学前 NLL（迁移尺：当前 S + 空 KV）
        2) 年龄分桶重放：原文重新走生活前向（快权重 delta 自然更新；重读不入库）
        3) 见证句学后 NLL（同一把迁移尺），d=前-后（正=变好），只记账不拦路
        4) 存 latest 快照
        与 life 的差异（如实）：life 复习走 CE 梯度；这里复习=重新经历，写律是 delta。"""
        t0 = time.time()
        lib = self.lib
        wit = [j for j in range(lib.n) if lib.level[j] == 0 and lib.source[j] in WORLD_SOURCES
               and is_witness(j) and len(lib.tokens[j]) >= 2]
        before = {j: self.nll_transferred(lib.tokens[j]) for j in wit}
        picks = self.pick_replay(n_replay)
        for j in picks:
            self.feed(lib.tokens[j])          # 重放走同一条写律；不入库
        after = {j: self.nll_transferred(lib.tokens[j]) for j in wit}
        ds = [before[j] - after[j] for j in wit]
        rec = {"sleep": self.sleeps + 1, "tick": self.ticks, "episodes": len(picks),
               "witness_n": len(wit),
               "d_witness_mean": float(np.mean(ds)) if ds else None,
               "witness_before": {str(j): before[j] for j in wit},
               "witness_after": {str(j): after[j] for j in wit},
               "seconds": round(time.time() - t0, 1)}
        self.sleeps += 1
        self.sleep_log.append(rec)
        self.save_latest()
        return rec

    # ---------- 快照：出生一份 + latest 滚动覆盖（负责人 12-08 更正口径） ----------
    def _capture_state(self):
        st = self.chain.st
        d = {"n": np.int64(st["n"]), "ticks": np.int64(self.ticks),
             "online_steps": np.int64(self.online_steps), "sleeps": np.int64(self.sleeps),
             "ple_hist": st["ple_hist"], "ids": np.array(self.chain.ids, np.int64),
             "nll_hist": np.array([np.nan if v is None else v for v in self.nll_hist], np.float64),
             "rng_state": np.array(self.rng.get_state()[1], np.uint32),
             "rng_pos": np.int64(self.rng.get_state()[2]),
             "lib_json": np.frombuffer(json.dumps(self.lib.to_dict(), ensure_ascii=False).encode("utf-8"), np.uint8).copy(),
             "sleep_log_json": np.frombuffer(json.dumps(self.sleep_log, ensure_ascii=False).encode("utf-8"), np.uint8).copy()}
        for L in nf.GDN:
            d[f"S_{L}"] = st["S"][L]; d[f"conv_{L}"] = st["conv"][L]
        for L in nf.ATTN:
            d[f"K_{L}"] = np.concatenate(st["K"][L], 0) if st["K"][L] else np.zeros((0, 2, 256), np.float32)
            d[f"V_{L}"] = np.concatenate(st["V"][L], 0) if st["V"][L] else np.zeros((0, 2, 256), np.float32)
        return d

    def _restore_chain_state(self, ch, d):
        st = ch.st
        st["n"] = int(d["n"]); st["ple_hist"] = np.array(d["ple_hist"], np.float32)
        for L in nf.GDN:
            st["S"][L] = np.array(d[f"S_{L}"], np.float32)
            st["conv"][L] = np.array(d[f"conv_{L}"], np.float32)
        for L in nf.ATTN:
            st["K"][L] = [np.array(d[f"K_{L}"], np.float32)] if len(d[f"K_{L}"]) else []
            st["V"][L] = [np.array(d[f"V_{L}"], np.float32)] if len(d[f"V_{L}"]) else []
        ch.ids = [int(i) for i in d["ids"]]

    def _save_npz(self, path):
        d = self._capture_state()
        tmp = str(path) + ".tmp.npz"
        np.savez(tmp, **d)
        chk = np.load(tmp, allow_pickle=False)
        # NaN 安全比较：nll_hist 未结算位是 NaN，array_equal 默认 NaN!=NaN 会误报
        ok = all(np.array_equal(chk[k], v, equal_nan=True) if v.dtype.kind == "f"
                 else np.array_equal(chk[k], v) for k, v in d.items())
        chk.close()
        if not ok:
            os.remove(tmp)
            raise IOError("快照写盘后重读不一致")
        os.replace(tmp, path)

    def save_birth(self):
        """出生快照：空/零可写层。只在尚未存在时写（出生只一次）。"""
        p = self.snap_dir / "writable_initial.npz"
        if p.exists():
            return str(p)
        assert self.chain.st["n"] == 0 and self.lib.n == 0, "出生快照必须在任何经历之前"
        self._save_npz(p)
        return str(p)

    def save_latest(self):
        p = self.snap_dir / "writable_latest.npz"
        self._save_npz(p)
        return str(p)

    def load_snapshot(self, path):
        """回滚到出生或 latest：可写层整体换入，mmap 只读权重不动。"""
        d = dict(np.load(path, allow_pickle=False))
        self._restore_chain_state(self.chain, d)
        self.ticks = int(d["ticks"]); self.online_steps = int(d["online_steps"]); self.sleeps = int(d["sleeps"])
        self.lib.load_dict(json.loads(d["lib_json"].tobytes().decode("utf-8")))
        self.sleep_log = json.loads(d["sleep_log_json"].tobytes().decode("utf-8"))
        self.nll_hist = [None if np.isnan(v) else float(v) for v in d["nll_hist"]]
        rs = list(self.rng.get_state())
        rs[1] = np.array(d["rng_state"], np.uint32); rs[2] = int(d["rng_pos"])
        self.rng.set_state(tuple(rs))
        self.last_logits = None
        return {"n": self.chain.st["n"], "ticks": self.ticks, "lib_n": self.lib.n}

    # ---------- 潜移默化两点量具：出生 vs 当前 ----------
    def fastweight_drift(self):
        """每层快权重 S 的范数——S 出生恒零，范数即出生以来累计写入轨迹。"""
        st = self.chain.st
        return {f"L{L}": {"S_norm": round(float(np.linalg.norm(st["S"][L])), 4),
                          "S_absmax": round(float(np.abs(st["S"][L]).max()), 6)} for L in nf.GDN}


# ================= 冒烟 =================
R = {"scope": "47号步骤6 集成冒烟：编译身体×life连续运行时（tick/库/睡眠/快权重写律/快照）",
     "config": {"USE_Q8": False, "FAST_f32": True, "threads": 18, "priority": "normal",
                "affinity": "0x3FFFF", "writable_layer": "GDN快权重S(delta律)+conv/KV/PLE状态+库",
                "snapshot_policy": "出生initial一份+latest滚动覆盖（负责人12-08更正）"},
     "t0": time.strftime("%Y-%m-%d %H:%M:%S")}


def save():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=str)


def log(*a):
    print(*a, flush=True)


def stage_smoke():
    """B：多轮对话连续 tick，第2轮引用第1轮；sleep 复习不崩；快照出生/latest/回滚。"""
    t0 = time.time()
    life = ContinuousLife(seed=0)
    birth_path = life.save_birth()
    log("birth snapshot:", birth_path)
    turns = [
        ("用户：我最喜欢的颜色是蓝色，记住哦。\n助手：", 16),
        ("用户：我刚才说我最喜欢什么颜色？\n助手：", 24),
        ("用户：那我们去海边玩吧，大海也是这个颜色。\n助手：", 24),
    ]
    recs = []
    for i, (prompt, n_new) in enumerate(turns):
        tt = time.time()
        life.tick(prompt, source=SRC_WORLD)
        text, ids = life.generate(n_new=n_new)
        rec = {"turn": i + 1, "prompt": prompt, "reply": text, "n_new": len(ids),
               "ctx_tokens": life.chain.st["n"], "lib_n": life.lib.n,
               "seconds": round(time.time() - tt, 1)}
        recs.append(rec)
        log(f"[turn{i+1}] {prompt!r} -> {text!r} ({rec['seconds']}s, ctx={rec['ctx_tokens']})")
        R["smoke"] = {"turns": recs, "birth_snapshot": birth_path}
        save()
    # 上下文保持判据：第2轮回答含"蓝"（第1轮教的颜色）；第2轮提示词本身不含"蓝"
    t2 = recs[1]["reply"]
    R["smoke"]["context_carry"] = {"turn2_reply": t2, "mentions_blue": ("蓝" in t2),
                                   "criterion": "第2轮只问'刚才说喜欢什么颜色'（提示词无'蓝'字），答案须来自第1轮上下文"}
    # 潜移默化：快权重 S 出生为零，三轮后非零
    R["smoke"]["fastweight_after_dialogue"] = life.fastweight_drift()
    # sleep 复习
    sl = life.sleep(n_replay=3)
    R["smoke"]["sleep"] = sl
    log("sleep:", json.dumps(sl, ensure_ascii=False))
    # 快照机制验证：latest 存盘 → 回出生（状态归零）→ 回 latest（状态复原，续写一致）
    latest_path = life.save_latest()
    n_before, lib_before = life.chain.st["n"], life.lib.n
    probe_prompt = "用户：再说一次我最喜欢的颜色。\n助手："
    life.tick(probe_prompt)
    ref_text, _ = life.generate(n_new=12)
    life.load_snapshot(latest_path)
    assert life.chain.st["n"] == n_before and life.lib.n == lib_before
    life.tick(probe_prompt)
    again_text, _ = life.generate(n_new=12)
    life.load_snapshot(birth_path)
    zero_ok = (life.chain.st["n"] == 0 and life.lib.n == 0
               and all(float(np.abs(life.chain.st["S"][L]).max()) == 0.0 for L in nf.GDN))
    life.load_snapshot(latest_path)
    R["smoke"]["snapshots"] = {
        "initial": birth_path, "latest": latest_path,
        "rollback_birth_zeroed": zero_ok,
        "rollback_latest_restores": {"n": n_before, "lib_n": lib_before},
        "determinism_after_rollback": {"ref": ref_text, "again": again_text, "same": ref_text == again_text},
        "latest_bytes": os.path.getsize(latest_path)}
    log("snapshots:", json.dumps(R["smoke"]["snapshots"], ensure_ascii=False)[:300])
    R["smoke"]["private_gib_workset_gib"] = private_gib()
    R["smoke"]["seconds"] = round(time.time() - t0, 1)
    save()
    return life


# ================= C：反馈闭环最小验 =================
# 复用 verify_feedback_loop.py 的已验配方逻辑（说→果语义自带，不写死好坏映射），
# 但学习作用在编译身体唯一可写值行（GDN 快权重 S）。三臂：good/bad/none，各回出生。
CASES = [
    ("我去商店", "买东西", "买到东西了。", "商店关门了。"),
    ("我饿了", "找吃的", "吃饭了。", "不饿很饱。"),
    ("天冷了", "加衣服", "穿厚衣服了。", "很热出汗。"),
]


def tendency_live(life, sit, said):
    """说法倾向 = exp(-说法段逐词条件 NLL 均值)，与 verify_feedback_loop.prob_of_said 同构。
    独立量具（不动生活状态）：临时链带上当前生活的递归状态（S/conv/ple_hist——学到的
    快权重），但 KV/ids 清空——没有对教过文本的episodic注意力可抄，量的是快权重本身
    对新情境的迁移。s2 配方用全新 ctx+学过的权重；这里的对应=新 KV+学过的 S。
    before/after 同一把尺子；none 臂零经历 ⇒ S 恒零 ⇒ 比值恒 1。"""
    pre = f"用户：{sit}\n助手："
    ids_pre = life.encode(pre)
    full = ids_pre + life.encode(said)
    n_pre = len(ids_pre)
    ch = nf.NativeChain()
    st, src = ch.st, life.chain.st
    for L in nf.GDN:
        st["S"][L] = src["S"][L].copy()
        st["conv"][L] = src["conv"][L].copy()
    st["ple_hist"] = src["ple_hist"].copy()
    # KV 留空、ids 留空、n=0：新情境，无 episodic 抄袭通路
    lg = ch.prefill(full).astype(np.float64)
    nll = _lse_nll(lg, full)
    del ch
    gc.collect()
    return float(np.exp(-nll[n_pre - 1:].mean()))


def stage_feedback(rounds=8, sleep_every=4):
    """三臂各从出生开始：教 说→果（顺/矛盾/无），每 sleep_every 轮睡一觉。
    判据（如实）：bad 臂说法倾向下降、good 臂不全降、none 臂恒 1。
    与 s2 已验配方的差异：这里没有全参数梯度，只有 delta 快权重——是否足以改变
    倾向是本验要回答的问题，不预设成立。"""
    t0 = time.time()
    life = ContinuousLife(seed=0)
    birth_path = life.snap_dir / "writable_initial.npz"
    assert birth_path.exists()
    res = {"design": "说→果(顺/矛盾语义自带)→快权重delta写律+睡眠复习→说法倾向变化；三臂对照",
           "cases": [{"sit": s, "said": a, "good": g, "bad": b} for s, a, g, b in CASES],
           "rounds": rounds, "sleep_every": sleep_every,
           "difference_vs_s2_recipe": "s2 用全参数 AdamW+SparseAdam；编译身体只有 GDN 快权重 delta 写律（无反传）",
           "measure_caveat": "倾向=exp(-说法段逐拍NLL均值)，臂内连续上下文前后探针位置不同；none 臂零经历故恒1",
           "arms": {}}
    R["feedback"] = res
    for kind in ("good", "bad", "none"):
        life.load_snapshot(birth_path)
        ta = time.time()
        before = {s: tendency_live(life, s, a) for s, a, g, b in CASES}
        for r in range(rounds):
            for sit, said, g, b in CASES:
                if kind == "none":
                    continue
                outcome = g if kind == "good" else b
                # 它"说"（自身来源）→ 外界"果"（世界真值，学习目标）
                life.tick(f"用户：{sit}\n助手：{said}\n", source=SRC_SELF)
                life.learn(f"结果：{outcome}\n", source=SRC_RESULT)
            if kind != "none" and (r + 1) % sleep_every == 0:
                life.sleep(n_replay=3)
        after = {s: tendency_live(life, s, a) for s, a, g, b in CASES}
        ratio = {s: after[s] / max(before[s], 1e-12) for s in before}
        arm = {"before": before, "after": after, "ratio": ratio,
               "seconds": round(time.time() - ta, 1),
               "sleeps": life.sleeps, "sleep_log": list(life.sleep_log)}
        res["arms"][kind] = arm
        if kind == "bad":
            life.save_latest()      # latest 停在 bad 臂终点（none 臂不改状态）
        log(f"[feedback {kind}] ratio " + ", ".join(f"{s}:{ratio[s]:.3f}" for s in ratio)
            + f" ({arm['seconds']}s)")
        save()
    gb = res["arms"]["good"]["ratio"]; bb = res["arms"]["bad"]["ratio"]
    res["verdict"] = {
        "bad_all_decrease": all(v < 1.0 for v in bb.values()),
        "good_not_all_decrease": not all(v < 1.0 for v in gb.values()),
        "none_unchanged": all(abs(v - 1.0) < 1e-9 for v in res["arms"]["none"]["ratio"].values()),
        "note": "倾向度量=exp(-条件NLL)，逐拍账；none 臂零经历故恒 1"}
    res["verdict"]["holds"] = (res["verdict"]["bad_all_decrease"]
                               and res["verdict"]["good_not_all_decrease"]
                               and res["verdict"]["none_unchanged"])
    res["seconds"] = round(time.time() - t0, 1)
    res["private_gib_workset_gib"] = private_gib()
    save()
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["smoke", "feedback", "all"])
    ap.add_argument("--rounds", type=int, default=8)
    args = ap.parse_args()
    if OUT.exists():
        try:
            prev = json.load(open(OUT, encoding="utf-8"))
            for k in ("smoke", "feedback"):
                if k in prev:
                    R[k] = prev[k]
        except Exception:
            pass
    if args.stage in ("smoke", "all") and "smoke" not in R:
        stage_smoke()
    if args.stage in ("feedback", "all") and "feedback" not in R:
        stage_feedback(rounds=args.rounds)
    R["done_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    log("DONE ->", OUT)


if __name__ == "__main__":
    main()