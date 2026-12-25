# -*- coding: utf-8 -*-
"""整步驻留引擎：compiled 35B 整链前向 + 递归状态常驻 GPU（OpenCL, gfx1030）。

架构（任务A）：
  - 权重 int8 mmap 直传卡上；GEMV 内核 fp32 点积后乘行 scale（与 q*scale 反量化
    矩乘同数学，仅 fp32 求和序差）。主干一次性上传常驻 ~3.1GiB。
  - 专家 30.75GiB int8 > 显存 => 显存 LRU slot 池（默认 2600 slot ≈ 7.6GiB），
    miss 时 host mmap 行读出上传（3MiB/专家 ≈ 0.2ms）。
  - 状态留卡：GDN S[30,32,128,128]、conv hist[30,3,8192]、attn KT/VT 转置缓存
    [10,2,256,cap]、PLE conv hist[9,8192]、位置 n。全部 cl buffer。
  - decode(T=1)：整步 ~950 kernel 链式 enqueue（预置 arg，4.3us/kernel），
    一次 finish，只回传 logits[T=1,248320]。
  - prefill(T>1)：gemm_i8 批量 + gdn_seq + attn_*_pf + moe_*_pf（按专家分组）。
  - PLE n-gram 哈希查表 host（整数哈希 + Engram mmap 16行/token），emb 上传。

对拍门（任务C）：vs _gate_ref_int8.npz（native_full int8 同源参照；
native_torch int8 已验 rel 9.1e-7）：logits rel<=1e-3、top1 一致、增量 vs 整段。

纪律：host 线程<=4、亲和 0xF、BELOW_NORMAL；不抢 retention 正验 CPU。
用法：
  python -I -X utf8 resident_engine.py --stage gate     # 对拍门
  python -I -X utf8 resident_engine.py --stage bench    # 基准
  python -I -X utf8 resident_engine.py --stage all
结果：C:\\权重研究\\reverse_35b\\resident_engine_bench.json
"""
import os, sys, json, time, ctypes, argparse
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

sys.path.insert(0, r"D:\研究\life")
from life.gpu import cl  # noqa: E402  只读复用已验运行时

ROOT = Path(r"C:\权重研究")
INT8_MM = Path(r"D:\权重研究_dump\qwen4_int8_mmap")
ENGRAM = Path(r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy")
GPU_DIR = Path(r"D:\研究\life\life\gpu")
OUT = ROOT / "reverse_35b" / "resident_engine_bench.json"

GDN = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38]
ATTN = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
GDN_SET = set(GDN)
GDN_IDX = {L: i for i, L in enumerate(GDN)}
ATTN_IDX = {L: i for i, L in enumerate(ATTN)}
PLE_MULT = [23703573157769, 20109073645365, 8052911324071]
PLE_OFF = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
           80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
PLE_VOC = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
           10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
PLE_EOS = 248044
_M64 = (1 << 64) - 1
VOCAB = 248320
KV_CAP = 4096


def _discipline():
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    h = k32.GetCurrentProcess()
    k32.SetPriorityClass(h, 0x4000)      # BELOW_NORMAL
    k32.SetProcessAffinityMask(h, 0xF)   # cores 0-3


def private_gib():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k32.GetCurrentProcess())
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(p), p.cb)
    return round(p.PrivateUsage / 2**30, 3), round(p.WorkingSetSize / 2**30, 3)


def _rope_cs(P):
    i = np.arange(32, dtype=np.float64)
    inv = 1e7 ** (-2.0 * i / 64)
    th = np.arange(P, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)


def _ceil(x, m):
    return (x + m - 1) // m * m


class _K:
    """预置参数 kernel：arg 只在变化时重设；纯 enqueue ~4.3us。"""
    __slots__ = ("dev", "h", "_vals")

    def __init__(self, dev, prog, name):
        self.dev = dev
        self.h = dev.kernel(prog, name)
        self._vals = {}

    def mem(self, i, buf):
        if self._vals.get(i) != ("m", buf):
            slot = cl.P(buf)
            cl._ck(cl._cl.clSetKernelArg(cl.P(self.h), i, ctypes.sizeof(cl.P), ctypes.byref(slot)), f"mem{i}")
            self._vals[i] = ("m", buf)
        return self

    def i32(self, i, v):
        if self._vals.get(i) != ("i", v):
            x = cl.I32(int(v))
            cl._ck(cl._cl.clSetKernelArg(cl.P(self.h), i, 4, ctypes.byref(x)), f"int{i}")
            self._vals[i] = ("i", v)
        return self

    def f32(self, i, v):
        if self._vals.get(i) != ("f", v):
            x = ctypes.c_float(float(v))
            cl._ck(cl._cl.clSetKernelArg(cl.P(self.h), i, 4, ctypes.byref(x)), f"f{i}")
            self._vals[i] = ("f", v)
        return self

    def go(self, g, local=None):
        gs = (cl.SZ * len(g))(*g)
        ls = (cl.SZ * len(local))(*local) if local else None
        cl._ck(cl._cl.clEnqueueNDRangeKernel(self.dev.q, cl.P(self.h), len(g), None, gs, ls, 0, None, None), "nd")


class ResidentEngine:
    def __init__(self, expert_slots=2600, kv_cap=KV_CAP, verbose=True):
        _discipline()
        self.verbose = verbose
        self.dev = cl.Device()
        src = (GPU_DIR / "kernels.cl").read_bytes() + b"\n" \
            + (GPU_DIR / "kernels_ext.cl").read_bytes() + b"\n" \
            + (GPU_DIR / "kernels_resident.cl").read_bytes()
        self.prog = self.dev.program(src)
        self.kv_cap = kv_cap
        self.expert_slots = expert_slots
        self._i8 = {}
        self._wb = {}
        self._fb = {}
        self._kc = {}
        self.vram_bytes = 0
        self.expert_upload_bytes = 0
        self.expert_miss = 0
        self.expert_hit = 0
        self.n_kernels_last = 0
        t0 = time.time()
        self._alloc_state()
        self._upload_backbone()
        self._alloc_expert_pool()
        self._alloc_workspace()
        self.reset()
        self.init_seconds = round(time.time() - t0, 1)
        if verbose:
            print(f"[resident] init {self.init_seconds}s vram {self.vram_bytes/2**30:.2f} GiB", flush=True)

    # ---------------- weights ----------------
    def _parts(self, name):
        if name not in self._i8:
            q = np.load(INT8_MM / (name + ".q.npy"), mmap_mode="r")
            s = np.load(INT8_MM / (name + ".scale.npy"), mmap_mode="r")
            self._i8[name] = (q, s)
        return self._i8[name]

    def _up(self, arr):
        b = self.dev.upload(np.ascontiguousarray(arr))
        self.vram_bytes += arr.nbytes
        return b

    def _empty(self, nbytes):
        b = self.dev.empty(nbytes)
        self.vram_bytes += nbytes
        return b

    def _w_i8(self, name):
        if name not in self._wb:
            q, s = self._parts(name)
            N = q.shape[0]
            K = int(np.prod(q.shape[1:])) if q.ndim > 1 else 1
            qb = self._up(np.ascontiguousarray(q.reshape(N, K)))
            sb = self._up(np.ascontiguousarray(s.reshape(-1), np.float32))
            self._wb[name] = (qb, sb, N, K)
        return self._wb[name]

    def _w_cat_i8(self, name, parts):
        if name not in self._wb:
            qs, ss = [], []
            for p in parts:
                q, s = self._parts(p)
                N = q.shape[0]
                K = int(np.prod(q.shape[1:]))
                qs.append(np.asarray(q.reshape(N, K)))
                ss.append(np.asarray(s.reshape(-1), np.float32))
            q = np.concatenate(qs, 0)
            s = np.concatenate(ss, 0)
            qb = self._up(q); sb = self._up(s)
            self._wb[name] = (qb, sb, q.shape[0], q.shape[1])
        return self._wb[name]

    def _w_f32(self, name):
        if name not in self._fb:
            q, s = self._parts(name)
            a = np.asarray(q, np.float32) * np.asarray(s, np.float32)
            self._fb[name] = self._up(np.ascontiguousarray(a))
        return self._fb[name]

    def _upload_backbone(self):
        for L in range(40):
            if L in GDN_SET:
                self._w_cat_i8(f"L{L}.qkv_ba", [f"blk_{L}_attn_qkv_gate_weight", f"blk_{L}_ssm_beta_alpha_weight"])
                self._w_i8(f"blk_{L}_ssm_out_weight")
                self._w_f32(f"blk_{L}_ssm_conv1d_weight")
                self._w_f32(f"blk_{L}_ssm_dt_bias")
                self._w_f32(f"blk_{L}_ssm_a")
                self._w_f32(f"blk_{L}_ssm_norm_weight")
            else:
                self._w_cat_i8(f"L{L}.qkv", [f"blk_{L}_attn_q_weight", f"blk_{L}_attn_k_weight", f"blk_{L}_attn_v_weight"])
                self._w_i8(f"blk_{L}_attn_output_weight")
                self._w_f32(f"blk_{L}_attn_q_norm_weight")
                self._w_f32(f"blk_{L}_attn_k_norm_weight")
            for br in ("attn", "ffn"):
                self._w_i8(f"blk_{L}_hc_{br}_down_inject_weight")
                self._w_i8(f"blk_{L}_hc_{br}_up_weight")
                self._w_f32(f"blk_{L}_hc_{br}_norm_weight")
            self._w_i8(f"blk_{L}_ffn_gate_inp_weight")
            self._w_cat_i8(f"L{L}.sh_gu", [f"blk_{L}_ffn_gate_shexp_weight", f"blk_{L}_ffn_up_shexp_weight"])
            self._w_i8(f"blk_{L}_ffn_down_shexp_weight")
            self._w_f32(f"blk_{L}_ffn_gate_inp_shexp_weight")
        self._w_i8("blk_1_ple_key_weight")
        self._w_i8("blk_1_ple_value_weight")
        for suf in ("ple_norm_key_weight", "ple_norm_query_weight", "ple_norm_conv_weight", "ple_conv1d_weight"):
            self._w_f32(f"blk_1_{suf}")
        self._w_i8("output_hc_down_weight")
        self._w_i8("output_hc_up_weight")
        self._w_f32("output_hc_norm_weight")
        self._w_i8("output_weight")
        self._w_i8("token_embd_weight")
        if self.verbose:
            print(f"[resident] backbone {self.vram_bytes/2**30:.2f} GiB", flush=True)

    # ---------------- state ----------------
    def _alloc_state(self):
        self.S_buf = self._empty(30 * 32 * 128 * 128 * 4)
        self.conv_hist = self._empty(30 * 3 * 8192 * 4)
        self.KT = self._empty(10 * 2 * 256 * self.kv_cap * 4)
        self.VT = self._empty(10 * 2 * 256 * self.kv_cap * 4)
        self.ple_hist = self._empty(9 * 8192 * 4)

    def _alloc_expert_pool(self):
        NS = self.expert_slots
        self.exp_qgu = self._empty(NS * 1024 * 2048)
        self.exp_sgu = self._empty(NS * 1024 * 4)
        self.exp_qd = self._empty(NS * 2048 * 512)
        self.exp_sd = self._empty(NS * 2048 * 4)
        self._slot_map = {}
        self._slot_lru = []
        self._free_slots = list(range(NS))
        self._slot_key = [None] * NS

    def _alloc_workspace(self):
        T = 64
        self.Tmax = T
        f = lambda n: self._empty(n * 4)
        self.R = f(T * 8192)
        self.xn = f(T * 8192)
        self.mixed = f(T * 2048)
        self.inj = f(T * 4)
        self.li = f(T * 260)
        self.lo = f(T * 256)
        self.gate_hc = f(T * 8192)
        self.out_branch = f(T * 4096)
        self.zall = f(T * 12352)
        self.co = f(T * 8192)
        self.qk = f(T * 32 * 128)
        self.v = f(T * 32 * 128)
        self.beta = f(T * 32)
        self.eg = f(T * 32)
        self.gdn_outs = f(T * 32 * 128)
        self.fin = f(T * 4096)
        self.qkv = f(T * 9216)
        self.qn = f(T * 16 * 256)
        self.kn = f(T * 2 * 256)
        self.vv = f(T * 2 * 256)
        self.scores = f(T * 16 * (self.kv_cap + T))
        self.probs = f(T * 16 * (self.kv_cap + T))
        self.attn_out = f(T * 16 * 256)
        self.gated = f(T * 4096)
        self.router_scores = f(T * 256)
        self.moe_idx = self._empty(T * 8 * 4)
        self.moe_w = f(T * 8)
        self.slot_ids = self._empty(256 * 4)
        self.hout = f(8 * 1024)
        self.moe_h = f(8 * 512)
        self.routed = f(T * 2048)
        self.sh_gu = f(T * 1024)
        self.sh_h = f(T * 512)
        self.sh = f(T * 2048)
        self.gi_dot = f(T)
        self.moe_out = f(T * 2048)
        self.emb = f(T * 2048)
        self.pe_emb = f(T * 2048)
        self.pe_val = f(T * 2048)
        self.pe_kn = f(T * 8192)
        self.pe_qn = f(T * 8192)
        self.pe_gate = f(T * 4)
        self.pe_gated = f(T * 8192)
        self.pe_normed = f(T * 8192)
        self.rn = f(T * 2048)
        self.logits = f(T * VOCAB)
        self.ids_buf = self._empty(T * 4)
        self.cs_buf = f(T * 32)
        self.sn_buf = f(T * 32)
        # prefill MoE workspace（E<=256 唯一专家, Tmax=64 行/专家）
        self.pf_xe = f(256 * T * 2048)
        self.pf_gu = f(256 * T * 1024)
        self.pf_h = f(256 * T * 512)
        self.pf_yd = f(256 * T * 2048)
        self.pf_w = f(256 * T)
        self.pf_row = self._empty(256 * T * 4)
        self.pf_cnt = self._empty(256 * 4)
        self._h_logits = np.empty((T, VOCAB), np.float32)
        self._h_idx = np.empty((T, 8), np.int32)
        self._h_w = np.empty((T, 8), np.float32)
        self._h_emb = np.empty((T, 2048), np.float32)
        self._h_ids = np.empty(T, np.int32)
        self._h_slot = np.empty(256, np.int32)
        self._h_row = np.zeros((256, T), np.int32)
        self._h_cnt = np.zeros(256, np.int32)
        self._h_pfw = np.zeros((256, T), np.float32)
        # 非阻塞 write 的 host 源必须活到 DMA 完成：按 slot 索引的持久 staging。
        # host 私有内存代价 NS*3MiB；NS=2600 时 7.6GiB 超预算 => staging 用环形
        # 小池（64 slot）+ 每次 upload 后 clFlush 并保证池循环周期 > DMA 深度。
        # 实测 3MiB write 0.2ms，64 slot 循环 = 12.8ms 远大于队列深度，安全。
        self._stage_n = 64
        self._stage_gu = np.empty((self._stage_n, 1024, 2048), np.int8)
        self._stage_sgu = np.empty((self._stage_n, 1024), np.float32)
        self._stage_qd = np.empty((self._stage_n, 2048, 512), np.int8)
        self._stage_sd = np.empty((self._stage_n, 2048), np.float32)
        self._stage_i = 0
        self._stage_events = [None] * self._stage_n   # 每 staging 槽最后一次非阻塞写的 event
        self._stage_small = np.empty((64, 4096), np.float32)
        self._stage_small_i = 0
        self._stage_small_events = [None] * 64

    def _k(self, name):
        if name not in self._kc:
            self._kc[name] = _K(self.dev, self.prog, name)
        return self._kc[name]

    def reset(self):
        # 60号R9根修：恢复全部引擎状态（save_state 注释列的 S/conv/KT/VT/ple_hist + n + ids）。
        # 原实现漏清 KT/VT——注意力按 NK=p0+T 只读 [0:NK]，正常路径读不到残留，
        # 但"长历史后 reset"（P9 每10轮 reset 后量 held-out）正是残留可被带进读数的场景；
        # 量具必须与历史无关：reset 后引擎状态逐位等于全新引擎。
        for buf, n in ((self.S_buf, 30 * 32 * 128 * 128), (self.conv_hist, 30 * 3 * 8192),
                       (self.ple_hist, 9 * 8192),
                       (self.KT, 10 * 2 * 256 * self.kv_cap),
                       (self.VT, 10 * 2 * 256 * self.kv_cap)):
            k = self._k("zero_f")
            k.mem(0, buf).i32(1, n)
            k.go((_ceil(n, 256),))
        self.n = 0
        self.ids = []
        self.dev.finish()

    # ---------------- PLE host lookup ----------------
    def _ple_emb(self, new_ids):
        if not hasattr(self, "_engram"):
            self._engram = np.load(ENGRAM, mmap_mode="r")
        ids = self.ids + list(new_ids)
        off = len(self.ids)
        emb = self._h_emb[:len(new_ids)]
        emb[:] = 0
        for ii in range(len(new_ids)):
            i = off + ii
            ctx = [ids[i]]
            cut = False
            for s in range(1, 3):
                t = -1 if i - s < 0 else int(ids[i - s])
                cut = cut or t < 0 or t == PLE_EOS
                ctx.append(PLE_EOS if cut else t)
            for ngr in range(2, 4):
                mixed = (ctx[0] * PLE_MULT[0]) & _M64
                for j in range(1, ngr):
                    mixed ^= (ctx[j] * PLE_MULT[j]) & _M64
                base = (ngr - 2) * 8
                for g in range(8):
                    h = base + g
                    row = mixed % PLE_VOC[h] + PLE_OFF[h]
                    emb[ii, h * 128:(h + 1) * 128] = self._engram[row]
        return emb

    # ---------------- expert LRU ----------------
    def _row_read(self, name, e, rows, cols):
        """ReadFile 整行顺序读（冷 NVMe ~1ms/MiB，比 mmap 4KB 页 fault 快 4x）。"""
        key = (name, "fh")
        fh = self._i8.get(key)
        if fh is None:
            import numpy.lib.format as fmt
            f = INT8_MM / (name + ".q.npy")
            fh = open(f, "rb")
            ver = fmt.read_magic(fh)
            shape, fo, dt = fmt._read_array_header(fh, ver)
            self._i8[key] = (fh, fh.tell())
        fh, off = self._i8[key]
        fh.seek(off + e * rows * cols)
        return np.frombuffer(fh.read(rows * cols), dtype=np.int8).reshape(rows, cols)

    def _scale_read(self, name, e, rows):
        """scale [256, rows, 1]：每专家块 rows*1 个 f32。"""
        key = (name, "sfh")
        fh = self._i8.get(key)
        if fh is None:
            import numpy.lib.format as fmt
            f = INT8_MM / (name + ".scale.npy")
            fh = open(f, "rb")
            ver = fmt.read_magic(fh)
            shape, fo, dt = fmt._read_array_header(fh, ver)
            self._i8[key] = (fh, fh.tell(), shape)
        fh, off, shape = self._i8[key]
        per = int(np.prod(shape[2:])) if len(shape) > 2 else 1
        fh.seek(off + e * rows * per * 4)
        return np.frombuffer(fh.read(rows * per * 4), dtype=np.float32).reshape(rows, per)

    def _expert_slot(self, L, e):
        key = (L, e)
        slot = self._slot_map.get(key)
        if slot is not None:
            self._slot_lru.remove(slot)
            self._slot_lru.append(slot)
            self.expert_hit += 1
            return slot
        if self._free_slots:
            slot = self._free_slots.pop()
        else:
            slot = self._slot_lru.pop(0)
            del self._slot_map[self._slot_key[slot]]
        self._slot_map[key] = slot
        self._slot_key[slot] = key
        self._slot_lru.append(slot)
        gq = self._row_read(f"blk_{L}_ffn_gate_exps_weight", e, 512, 2048)
        uq = self._row_read(f"blk_{L}_ffn_up_exps_weight", e, 512, 2048)
        dq = self._row_read(f"blk_{L}_ffn_down_exps_weight", e, 2048, 512)
        gs = self._scale_read(f"blk_{L}_ffn_gate_exps_weight", e, 512)
        us = self._scale_read(f"blk_{L}_ffn_up_exps_weight", e, 512)
        ds = self._scale_read(f"blk_{L}_ffn_down_exps_weight", e, 2048)
        # 60号根修：环形 staging 槽复用前必须等它上一次非阻塞 DMA 真正完成。
        # 原注释宣称"每次 upload 后 clFlush + 64 槽循环远大于队列深度"，但 clFlush 从未被调
        # （cl.py 也没绑定）；且一层 ~100 专家上传 > 64 槽 ⇒ 同层内就循环覆写。
        # AMD 驱动把非阻塞 write 攒在 host 队列延迟提交（下一个 blocking 操作才 flush），
        # 冷磁盘首跑时 staging 槽在 DMA 未决期间被覆写 ⇒ 专家权重损坏（实测首跑 rel 0.2 双峰，
        # 页缓存热后正常；blocking 写/每写 finish 均消除，event 等待是零热态开销的根修）。
        # 修法＝把"调用方保证"变成真保证：每个 staging 槽挂 event，复用前 clWaitForEvents。
        j = self._stage_i
        self._stage_i = (j + 1) % self._stage_n
        ev = self._stage_events[j]
        if ev is not None:
            evp = cl.P(int(ev.value))
            cl._ck(cl._cl.clWaitForEvents(1, ctypes.byref(evp)), "wait_stage")
            cl._cl.clReleaseEvent(evp)
            self._stage_events[j] = None
        gu = self._stage_gu[j]
        gu[:512] = gq
        gu[512:] = uq
        sgu = self._stage_sgu[j]
        sgu[:512] = gs.reshape(-1)
        sgu[512:] = us.reshape(-1)
        qd = self._stage_qd[j]
        qd[:] = dq
        sd = self._stage_sd[j]
        sd[:] = ds.reshape(-1)
        self._write_at(self.exp_qgu, slot * 1024 * 2048, gu)
        self._write_at(self.exp_sgu, slot * 1024 * 4, sgu)
        self._write_at(self.exp_qd, slot * 2048 * 512, qd)
        ev = self._write_at(self.exp_sd, slot * 2048 * 4, sd, want_event=True)
        self._stage_events[j] = ev   # 最后一次写（同队列有序）完成 ⇒ 本槽 4 次写全完成
        self.expert_upload_bytes += gu.nbytes + sgu.nbytes + qd.nbytes + sd.nbytes
        self.expert_miss += 1
        return slot

    def _write_at(self, buf, off, arr, want_event=False):
        """大块专家上传：非阻塞 + 持久环形 staging 源。
        60号根修：want_event=True 返回本次写的 event（挂到 slot，复用前等待）。
        同一 in-order 队列上 event 完成 ⇒ 之前所有写完成 ⇒ staging 槽可安全覆写。"""
        arr = np.ascontiguousarray(arr)
        if want_event:
            ev = cl.P()
            cl._ck(cl._cl.clEnqueueWriteBuffer(self.dev.q, cl.P(buf), 0, off, arr.nbytes,
                                               ctypes.cast(arr.ctypes.data, cl.P), 0, None,
                                               ctypes.byref(ev)), "write_at_ev")
            return ev
        cl._ck(cl._cl.clEnqueueWriteBuffer(self.dev.q, cl.P(buf), 0, off, arr.nbytes,
                                           ctypes.cast(arr.ctypes.data, cl.P), 0, None, None), "write_at")
        return None

    def _write_buf(self, buf, arr):
        """小上传（<=4096 元素）：非阻塞 + 持久环形源，避免每层 blocking drain
        （AMD 驱动每次 blocking 同步 ~0.5ms pipeline 重启，40层x2 次曾占 ~40ms/step）。
        大上传：阻塞写（源可为临时数组）。"""
        arr = np.ascontiguousarray(arr)
        if arr.size <= 4096:
            j = self._stage_small_i
            self._stage_small_i = (j + 1) % 64
            # 60号根修：小 staging 环同样须等上一次 DMA 完成再覆写（同专家 staging 竞态）。
            ev = self._stage_small_events[j]
            if ev is not None:
                evp = cl.P(int(ev.value))
                cl._ck(cl._cl.clWaitForEvents(1, ctypes.byref(evp)), "wait_stage_small")
                cl._cl.clReleaseEvent(evp)
            self._stage_small[j, :arr.size] = arr.reshape(-1).view(np.float32)
            evn = cl.P()
            cl._ck(cl._cl.clEnqueueWriteBuffer(self.dev.q, cl.P(buf), 0, 0, arr.nbytes,
                                               ctypes.cast(self._stage_small[j].ctypes.data, cl.P), 0, None,
                                               ctypes.byref(evn)), "write_nb")
            self._stage_small_events[j] = evn
        else:
            cl._ck(cl._cl.clEnqueueWriteBuffer(self.dev.q, cl.P(buf), 1, 0, arr.nbytes,
                                               ctypes.cast(arr.ctypes.data, cl.P), 0, None, None), "write")

    # ---------------- primitives ----------------
    def _gemv(self, xbuf, wname, ybuf, T):
        qb, sb, N, K = self._wb[wname]
        if T == 1:
            k = self._k("gemv_i8")
            k.mem(0, xbuf).mem(1, qb).mem(2, sb).mem(3, ybuf).i32(4, N).i32(5, K // 4)
            k.go((_ceil(N, 8) // 8 * 64,), local=(64,))
        else:
            k = self._k("gemm_i8")
            k.mem(0, xbuf).mem(1, qb).mem(2, sb).mem(3, ybuf).i32(4, T).i32(5, N).i32(6, K // 4)
            k.go((_ceil(N, 8) // 8 * 64, T), local=(64, 1))

    def _hc_mix(self, L, br, T):
        gamma = self._w_f32(f"blk_{L}_hc_{br}_norm_weight")
        k = self._k("hc_norm")
        k.mem(0, self.R).mem(1, gamma).mem(2, self.xn).i32(3, T)
        k.go((T * 4 * 256,), local=(256,))
        self._gemv(self.xn, f"blk_{L}_hc_{br}_down_inject_weight", self.li, T)
        if T == 1:
            qb, sb, N, K = self._wb[f"blk_{L}_hc_{br}_up_weight"]
            k = self._k("hc_up")
            k.mem(0, self.li).mem(1, qb).mem(2, sb).mem(3, self.gate_hc)
            k.go((1024 * 64,), local=(64,))
            k = self._k("hc_mix_fin")
            k.mem(0, self.xn).mem(1, self.gate_hc).mem(2, self.li).mem(3, self.mixed).mem(4, self.inj)
            k.go((256,), local=(256,))
        else:
            k = self._k("hc_lo")
            k.mem(0, self.li).mem(1, self.lo).i32(2, T)
            k.go((_ceil(T * 256, 256),))
            self._gemv(self.lo, f"blk_{L}_hc_{br}_up_weight", self.gate_hc, T)
            k = self._k("hc_mix_fin_pf")
            k.mem(0, self.xn).mem(1, self.gate_hc).mem(2, self.li).mem(3, self.mixed).mem(4, self.inj).i32(5, T)
            k.go((T * 256,), local=(256,))

    def _hc_combine(self, outbuf, T):
        k = self._k("hc_combine")
        k.mem(0, self.R).mem(1, outbuf).mem(2, self.inj).i32(3, T)
        k.go((_ceil(T * 8192, 256),))

    def _gdn(self, L, T):
        gi = GDN_IDX[L]
        self._gemv(self.mixed, f"L{L}.qkv_ba", self.zall, T)
        convw = self._w_f32(f"blk_{L}_ssm_conv1d_weight")
        hoff = gi * 3 * 8192
        if T == 1:
            k = self._k("gdn_conv")
            k.mem(0, self.zall).mem(1, convw).mem(2, self.co).mem(3, self.conv_hist).i32(4, hoff)
            k.go((32 * 256,), local=(256,))
        else:
            k = self._k("gdn_conv_pf")
            k.mem(0, self.zall).mem(1, convw).mem(2, self.co).mem(3, self.conv_hist).i32(4, hoff).i32(5, T).i32(6, 12352)
            k.go((32 * 256, T), local=(256, 1))
        k = self._k("gdn_qknorm")
        k.mem(0, self.co).mem(1, self.qk).i32(2, T)
        k.go((32 * 128, T), local=(128, 1))
        k = self._k("gdn_vcopy")
        k.mem(0, self.co).mem(1, self.v).i32(2, T)
        k.go((_ceil(T * 4096, 256),))
        dt = self._w_f32(f"blk_{L}_ssm_dt_bias")
        A = self._w_f32(f"blk_{L}_ssm_a")
        k = self._k("gdn_beta_eg")
        k.mem(0, self.zall).mem(1, dt).mem(2, A).mem(3, self.beta).mem(4, self.eg).i32(5, T)
        k.go((_ceil(T * 32, 64),))
        soff = gi * 32 * 128 * 128
        if T == 1:
            k = self._k("gdn_step")
            k.mem(0, self.S_buf).mem(1, self.qk).mem(2, self.v).mem(3, self.beta).mem(4, self.eg).mem(5, self.gdn_outs).i32(6, soff)
            k.go((32 * 128,), local=(128,))
        else:
            k = self._k("gdn_seq")
            k.mem(0, self.S_buf).mem(1, self.qk).mem(2, self.v).mem(3, self.beta).mem(4, self.eg).mem(5, self.gdn_outs).i32(6, T).i32(7, soff)
            k.go((32 * 128,), local=(128,))
        gamma = self._w_f32(f"blk_{L}_ssm_norm_weight")
        k = self._k("gdn_normgate")
        k.mem(0, self.gdn_outs).mem(1, self.zall).mem(2, gamma).mem(3, self.fin).i32(4, T)
        k.go((32 * 128, T), local=(128, 1))
        self._gemv(self.fin, f"blk_{L}_ssm_out_weight", self.out_branch, T)

    def _attn(self, L, T):
        ai = ATTN_IDX[L]
        p0 = self.n
        NK = p0 + T
        assert NK <= self.kv_cap, f"KV cap {self.kv_cap} 超出（{NK}）"
        self._gemv(self.mixed, f"L{L}.qkv", self.qkv, T)
        # rope cos/sin host f64 -> upload [T,32]
        cs, sn = _rope_cs(p0 + T)
        self._write_buf(self.cs_buf, cs[p0:p0 + T])
        self._write_buf(self.sn_buf, sn[p0:p0 + T])
        gq = self._w_f32(f"blk_{L}_attn_q_norm_weight")
        gk = self._w_f32(f"blk_{L}_attn_k_norm_weight")
        k = self._k("attn_qnorm_rope")
        k.mem(0, self.qkv).mem(1, gq).mem(2, self.cs_buf).mem(3, self.sn_buf).mem(4, self.qn).i32(5, T)
        k.go((16 * 256, T), local=(256, 1))
        k = self._k("attn_knorm_rope")
        k.mem(0, self.qkv).mem(1, gk).mem(2, self.cs_buf).mem(3, self.sn_buf).mem(4, self.kn).i32(5, T)
        k.go((2 * 256, T), local=(256, 1))
        k = self._k("attn_vcopy")
        k.mem(0, self.qkv).mem(1, self.vv).i32(2, T)
        k.go((_ceil(T * 512, 256),))
        koff = ai * 2 * 256 * self.kv_cap
        k = self._k("kv_append")
        k.mem(0, self.kn).mem(1, self.vv).mem(2, self.KT).mem(3, self.VT)
        k.i32(4, koff).i32(5, koff).i32(6, T).i32(7, p0).i32(8, self.kv_cap)
        k.go((_ceil(T * 512, 256),))
        nb = _ceil(NK, 64) // 64
        if T == 1:
            k = self._k("attn_scores")
            k.mem(0, self.qn).mem(1, self.KT).mem(2, self.scores).i32(3, koff).i32(4, NK).i32(5, self.kv_cap)
            k.go((16 * 64, nb), local=(64, 1))
            k = self._k("attn_probs")
            k.mem(0, self.scores).mem(1, self.probs).i32(2, NK)
            k.go((16 * 256,), local=(256,))
            k = self._k("attn_av")
            k.mem(0, self.probs).mem(1, self.VT).mem(2, self.attn_out).i32(3, koff).i32(4, NK).i32(5, self.kv_cap)
            k.go((16 * 64, 256), local=(64, 1))
        else:
            k = self._k("attn_scores_pf")
            k.mem(0, self.qn).mem(1, self.KT).mem(2, self.scores).i32(3, koff).i32(4, T).i32(5, p0).i32(6, NK).i32(7, self.kv_cap)
            k.go((16 * 64, nb, T), local=(64, 1, 1))
            k = self._k("attn_probs_pf")
            k.mem(0, self.scores).mem(1, self.probs).i32(2, T).i32(3, NK)
            k.go((16 * 256, T), local=(256, 1))
            k = self._k("attn_av_pf")
            k.mem(0, self.probs).mem(1, self.VT).mem(2, self.attn_out).i32(3, koff).i32(4, T).i32(5, NK).i32(6, self.kv_cap)
            k.go((16 * 64, 256, T), local=(64, 1, 1))
        k = self._k("attn_gate")
        k.mem(0, self.attn_out).mem(1, self.qkv).mem(2, self.gated).i32(3, T)
        k.go((_ceil(T * 4096, 256),))
        self._gemv(self.gated, f"blk_{L}_attn_output_weight", self.out_branch, T)

    def _moe_decode(self, L):
        self._gemv(self.mixed, f"blk_{L}_ffn_gate_inp_weight", self.router_scores, 1)
        k = self._k("moe_route")
        k.mem(0, self.router_scores).mem(1, self.moe_idx).mem(2, self.moe_w).i32(3, 1)
        k.go((256,), local=(256,))
        # 读回 idx（8 int）——唯一每层 host 同步点。用 blocking read 小数据。
        cl._ck(cl._cl.clEnqueueReadBuffer(self.dev.q, cl.P(self.moe_idx), 1, 0, 32,
                                          ctypes.cast(self._h_idx.ctypes.data, cl.P), 0, None, None), "rd_idx")
        slots = self._h_slot[:8]
        for j in range(8):
            slots[j] = self._expert_slot(L, int(self._h_idx[0, j]))
        self._write_buf(self.slot_ids, slots)
        # zero routed
        k = self._k("zero_f")
        k.mem(0, self.routed).i32(1, 2048)
        k.go((2048,))
        k = self._k("moe_gate_up")
        k.mem(0, self.mixed).mem(1, self.exp_qgu).mem(2, self.exp_sgu).mem(3, self.slot_ids).mem(4, self.hout).i32(5, 8)
        k.go((128 * 64, 8), local=(64, 1))
        k = self._k("silu_mul8")
        k.mem(0, self.hout).mem(1, self.moe_h).i32(2, 8)
        k.go((8 * 512,))
        k = self._k("moe_down")
        k.mem(0, self.moe_h).mem(1, self.exp_qd).mem(2, self.exp_sd).mem(3, self.moe_w).mem(4, self.slot_ids).mem(5, self.routed).i32(6, 8)
        k.go((256 * 64, 8), local=(64, 1))
        # shared expert
        self._gemv(self.mixed, f"L{L}.sh_gu", self.sh_gu, 1)
        k = self._k("silu_mul1")
        k.mem(0, self.sh_gu).mem(1, self.sh_h)
        k.go((512,))
        self._gemv(self.sh_h, f"blk_{L}_ffn_down_shexp_weight", self.sh, 1)
        # gi_dot: gi 是 [1,2048] f32 向量 => 用 gemv_f32? 没有。用 dequant 后 ew?
        # gi 已 _w_f32 上传 [2048]。点积用专用小 kernel（dot2048）。
        k = self._k("dot2048")
        k.mem(0, self.mixed).mem(1, self._fb[f"blk_{L}_ffn_gate_inp_shexp_weight"]).mem(2, self.gi_dot)
        k.go((64,), local=(64,))
        k = self._k("moe_fin")
        k.mem(0, self.routed).mem(1, self.sh).mem(2, self.gi_dot).mem(3, self.moe_out)
        k.go((2048,))

    def _moe_prefill(self, L, T):
        self._gemv(self.mixed, f"blk_{L}_ffn_gate_inp_weight", self.router_scores, T)
        k = self._k("moe_route")
        k.mem(0, self.router_scores).mem(1, self.moe_idx).mem(2, self.moe_w).i32(3, T)
        k.go((T * 256,), local=(256,))
        cl._ck(cl._cl.clEnqueueReadBuffer(self.dev.q, cl.P(self.moe_idx), 1, 0, T * 8 * 4,
                                          ctypes.cast(self._h_idx.ctypes.data, cl.P), 0, None, None), "rd_idx")
        cl._ck(cl._cl.clEnqueueReadBuffer(self.dev.q, cl.P(self.moe_w), 1, 0, T * 8 * 4,
                                          ctypes.cast(self._h_w.ctypes.data, cl.P), 0, None, None), "rd_w")
        idx = self._h_idx[:T]
        w = self._h_w[:T]
        uniq = np.unique(idx)
        E = len(uniq)
        cnt = self._h_cnt
        cnt[:E] = 0
        row = self._h_row
        pfw = self._h_pfw
        epos = {int(e): i for i, e in enumerate(uniq)}
        for t in range(T):
            for j in range(8):
                e = int(idx[t, j])
                ei = epos[e]
                c = int(cnt[ei])
                row[ei, c] = t
                pfw[ei, c] = w[t, j]
                cnt[ei] = c + 1
        slots = self._h_slot[:E]
        for i, e in enumerate(uniq):
            slots[i] = self._expert_slot(L, int(e))
        self._write_buf(self.slot_ids, slots)
        self._write_buf(self.pf_cnt, cnt[:E])
        # pf_row/pf_w 的 device 布局行宽固定 Tmax（kernel 用 e*Tmax+j 索引），
        # 上传必须保持 Tmax 行宽（截 [:T] 会变连续 (E,T) 导致错位）。
        self._write_buf(self.pf_row, np.ascontiguousarray(row[:E]))
        self._write_buf(self.pf_w, np.ascontiguousarray(pfw[:E]))
        k = self._k("zero_f")
        k.mem(0, self.routed).i32(1, T * 2048)
        k.go((_ceil(T * 2048, 256),))
        k = self._k("moe_gather")
        k.mem(0, self.mixed).mem(1, self.pf_row).mem(2, self.pf_cnt).mem(3, self.pf_xe).i32(4, self.Tmax).i32(5, E)
        k.go((self.Tmax * 256, E), local=(256, 1))
        k = self._k("moe_gate_up_pf")
        k.mem(0, self.pf_xe).mem(1, self.exp_qgu).mem(2, self.exp_sgu).mem(3, self.slot_ids).mem(4, self.pf_cnt).mem(5, self.pf_gu).i32(6, self.Tmax).i32(7, E)
        k.go((128 * 64, E * self.Tmax), local=(64, 1))
        k = self._k("silu_mul_pf")
        k.mem(0, self.pf_gu).mem(1, self.pf_h).mem(2, self.pf_cnt).i32(3, self.Tmax).i32(4, E)
        k.go((self.Tmax * 256, E), local=(256, 1))
        k = self._k("moe_down_pf")
        k.mem(0, self.pf_h).mem(1, self.exp_qd).mem(2, self.exp_sd).mem(3, self.slot_ids).mem(4, self.pf_cnt).mem(5, self.pf_yd).i32(6, self.Tmax).i32(7, E)
        k.go((256 * 64, E * self.Tmax), local=(64, 1))
        k = self._k("moe_scatter_pf")
        k.mem(0, self.pf_yd).mem(1, self.pf_w).mem(2, self.pf_row).mem(3, self.pf_cnt).mem(4, self.routed).i32(5, self.Tmax).i32(6, E)
        k.go((self.Tmax * 256, E), local=(256, 1))
        # shared expert batched
        self._gemv(self.mixed, f"L{L}.sh_gu", self.sh_gu, T)
        k = self._k("silu_mul_pf1")
        k.mem(0, self.sh_gu).mem(1, self.sh_h).i32(2, T)
        k.go((_ceil(T * 512, 256),))
        self._gemv(self.sh_h, f"blk_{L}_ffn_down_shexp_weight", self.sh, T)
        k = self._k("dot2048_pf")
        k.mem(0, self.mixed).mem(1, self._fb[f"blk_{L}_ffn_gate_inp_shexp_weight"]).mem(2, self.gi_dot).i32(3, T)
        k.go((T * 64,), local=(64,))
        k = self._k("moe_fin_pf")
        k.mem(0, self.routed).mem(1, self.sh).mem(2, self.gi_dot).mem(3, self.moe_out).i32(4, T)
        k.go((_ceil(T * 2048, 256),))

    def _ple(self, T):
        # key [8192,2048] -> pe_kn[T,8192]; val [2048,2048] -> pe_val[T,2048]
        self._gemv(self.pe_emb, "blk_1_ple_key_weight", self.pe_kn, T)
        self._gemv(self.pe_emb, "blk_1_ple_value_weight", self.pe_val, T)
        gk = self._w_f32("blk_1_ple_norm_key_weight")
        gq = self._w_f32("blk_1_ple_norm_query_weight")
        k = self._k("hc_norm")
        # kn normed -> pe_qn; R normed -> xn（xn 此时空闲）
        k.mem(0, self.pe_kn).mem(1, gk).mem(2, self.pe_qn).i32(3, T)
        k.go((T * 4 * 256,), local=(256,))
        k.mem(0, self.R).mem(1, gq).mem(2, self.xn)
        k.go((T * 4 * 256,), local=(256,))
        k = self._k("ple_gate")
        k.mem(0, self.pe_qn).mem(1, self.xn).mem(2, self.pe_gate).i32(3, T)
        k.go((4 * 256, T), local=(256, 1))
        k = self._k("ple_gated")
        k.mem(0, self.pe_val).mem(1, self.pe_gate).mem(2, self.pe_gated).i32(3, T)
        k.go((_ceil(T * 8192, 256),))
        gc = self._w_f32("blk_1_ple_norm_conv_weight")
        k = self._k("hc_norm")
        k.mem(0, self.pe_gated).mem(1, gc).mem(2, self.pe_normed).i32(3, T)
        k.go((T * 4 * 256,), local=(256,))
        convw = self._w_f32("blk_1_ple_conv1d_weight")
        if T == 1:
            k = self._k("ple_conv")
            k.mem(0, self.pe_normed).mem(1, convw).mem(2, self.pe_gated).mem(3, self.R).mem(4, self.ple_hist).i32(5, 0)
            k.go((32 * 256,), local=(256,))
        else:
            k = self._k("ple_conv_pf")
            k.mem(0, self.pe_normed).mem(1, convw).mem(2, self.pe_gated).mem(3, self.R).mem(4, self.ple_hist).i32(5, 0).i32(6, T)
            k.go((32 * 256, T), local=(256, 1))

    def _output(self, T):
        gamma = self._w_f32("output_hc_norm_weight")
        k = self._k("hc_norm")
        k.mem(0, self.R).mem(1, gamma).mem(2, self.xn).i32(3, T)
        k.go((T * 4 * 256,), local=(256,))
        self._gemv(self.xn, "output_hc_down_weight", self.li, T)   # li [T,256]（down 256 行）
        k = self._k("out_lo")
        k.mem(0, self.li).mem(1, self.lo).i32(2, T)
        k.go((_ceil(T * 256, 256),))
        self._gemv(self.lo, "output_hc_up_weight", self.gate_hc, T)
        k = self._k("out_fin")
        k.mem(0, self.xn).mem(1, self.gate_hc).mem(2, self.rn).i32(3, T)
        k.go((T * 256,), local=(256,))
        self._gemv(self.rn, "output_weight", self.logits, T)

    # ---------------- whole step ----------------
    def _run(self, new_ids):
        new_ids = [int(i) for i in new_ids]
        T = len(new_ids)
        assert T <= self.Tmax
        assert self.n + T <= self.kv_cap
        self._h_ids[:T] = new_ids
        self._write_buf(self.ids_buf, self._h_ids[:T])
        pe = self._ple_emb(new_ids)
        self._write_buf(self.pe_emb, pe)
        k = self._k("emb_i8")
        qb, sb, N, K = self._wb["token_embd_weight"]
        k.mem(0, qb).mem(1, sb).mem(2, self.ids_buf).mem(3, self.emb).i32(4, T)
        k.go((T * 256,), local=(256,))
        k = self._k("hc_init")
        k.mem(0, self.emb).mem(1, self.R).i32(2, T)
        k.go((_ceil(T * 8192, 256),))
        for L in range(40):
            if L == 1:
                self._ple(T)
            self._hc_mix(L, "attn", T)
            if L in GDN_SET:
                self._gdn(L, T)
            else:
                self._attn(L, T)
            self._hc_combine(self.out_branch, T)
            self._hc_mix(L, "ffn", T)
            if T == 1:
                self._moe_decode(L)
            else:
                self._moe_prefill(L, T)
            self._hc_combine(self.moe_out, T)
        self._output(T)
        self.n += T
        self.ids.extend(new_ids)
        # 只回传 logits
        out = self._h_logits[:T]
        cl._ck(cl._cl.clEnqueueReadBuffer(self.dev.q, cl.P(self.logits), 1, 0, T * VOCAB * 4,
                                          ctypes.cast(out.ctypes.data, cl.P), 0, None, None), "rd_logits")
        return out.copy()

    def prefill(self, ids):
        return self._run_chunked(list(ids))

    def step(self, tid):
        return self._run_chunked([int(tid)])[0]

    def _run_chunked(self, ids):
        out = []
        for i in range(0, len(ids), self.Tmax):
            chunk = ids[i:i + self.Tmax]
            out.append(self._run(chunk))
        return np.concatenate(out, 0)


# ================= 对拍门 / 基准 =================
def rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def stage_gate(eng):
    z = np.load(ROOT / "tmp_psi" / "_gate_ref_int8.npz")
    gates = []
    for key, tag in (("t16", "feedback_T16"), ("t50", "cases_T50")):
        ids = z[f"{key}_ids"].tolist()
        ref = z[f"{key}_logits"]
        eng.reset()
        t0 = time.time()
        lg = eng.prefill(ids)
        dt = time.time() - t0
        r = rel(lg, ref)
        top1 = bool((lg.argmax(1) == ref.argmax(1)).all())
        gates.append({"input": tag, "T": len(ids), "rel": r, "top1_all_match": top1,
                      "seconds": round(dt, 2)})
        print(f"[gate {tag}] rel={r:.2e} top1={top1} ({dt:.1f}s)", flush=True)
    for sit in ("我去商店", "我饿了", "天冷了"):
        ids = z[f"probe_{sit}_ids"].tolist()
        ref = z[f"probe_{sit}_logits"]
        eng.reset()
        lg = eng.prefill(ids)
        r = rel(lg, ref)
        gates.append({"input": f"probe_{sit}", "T": len(ids), "rel": r,
                      "top1_all_match": bool((lg.argmax(1) == ref.argmax(1)).all())})
        print(f"[gate probe {sit}] rel={r:.2e}", flush=True)
    # 增量 vs 整段
    ids = z["t50_ids"].tolist()
    ref = z["t50_logits"]
    eng.reset()
    eng.prefill(ids[:20])
    last = eng.prefill(ids[20:])
    r_inc = rel(last[-1], ref[-1])
    gates.append({"input": "incremental_vs_prefill_last", "rel": r_inc})
    print(f"[gate incremental] rel={r_inc:.2e}", flush=True)
    # 逐 token decode vs 整段（状态驻留正确性）
    eng.reset()
    eng.prefill(ids[:20])
    step_logits = np.stack([eng.step(t) for t in ids[20:]])
    r_step = rel(step_logits, ref[20:])
    top1_step = bool((step_logits.argmax(1) == ref[20:].argmax(1)).all())
    gates.append({"input": "decode_steps_vs_prefill", "rel": r_step, "top1_all_match": top1_step})
    print(f"[gate decode] rel={r_step:.2e} top1={top1_step}", flush=True)
    return {"gates": gates, "max_rel": max(g["rel"] for g in gates),
            "threshold": 1e-3,
            "pass": all(g["rel"] <= 1e-3 for g in gates),
            "top1_all": all(g.get("top1_all_match", True) for g in gates)}


def stage_bench(eng, n_steps=30):
    z = np.load(ROOT / "tmp_psi" / "_gate_ref_int8.npz")
    ids = z["t50_ids"].tolist()
    res = {}
    # prefill 延迟。cold = 专家文件页缓存冷（首次读）；warm = 同进程再跑（页缓存热，
    # 但 LRU 容量 < T50 唯一专家数 => 仍全 miss 上传，warm 只省磁盘 IO）。
    eng.reset()
    eng.expert_miss = eng.expert_hit = 0
    t0 = time.time()
    eng.prefill(ids)
    res["prefill_T50_cold_s"] = round(time.time() - t0, 3)
    res["prefill_cold_expert_miss"] = eng.expert_miss
    t0 = time.time()
    eng.reset()
    eng.prefill(ids)
    res["prefill_T50_warm_s"] = round(time.time() - t0, 3)
    res["prefill_note"] = ("T50 每层激活 ~200 专家 x40层 ≈ 8000 唯一 (L,e) > slot 容量，"
                           "prefill 必流式上传全部激活专家；warm 省磁盘 IO 不省上传。")
    # decode step 延迟（稳态）
    eng.reset()
    eng.prefill(ids)
    ts = []
    miss0 = eng.expert_miss
    hit0 = eng.expert_hit
    for i in range(n_steps):
        tid = ids[i % len(ids)]
        t0 = time.perf_counter()
        eng.step(tid)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    res["step_ms_mean"] = round(float(ts.mean()) * 1e3, 2)
    res["step_ms_median"] = round(float(np.median(ts)) * 1e3, 2)
    res["step_ms_p90"] = round(float(np.percentile(ts, 90)) * 1e3, 2)
    res["step_expert_miss_per_step"] = round((eng.expert_miss - miss0) / n_steps, 1)
    res["step_expert_hit_per_step"] = round((eng.expert_hit - hit0) / n_steps, 1)
    res["n_steps"] = n_steps
    res["tokens_per_s"] = round(1.0 / float(ts.mean()), 2)
    # CPU18 参照（native_torch int8 gate 已验回执，18线程，含 mmap 反量化）
    try:
        fb = json.load(open(ROOT / "reverse_35b" / "native_torch_feedback.json", encoding="utf-8"))
        g = {x["input"]: x for x in fb["gate"]["gates"]}
        res["cpu18_ref"] = {
            "prefill_T16_s": g["feedback_T16"]["seconds"],
            "prefill_T50_s": g["cases_T50"]["seconds"],
            "source": "native_torch_feedback.json gate (int8, 18线程, 含mmap反量化)",
        }
    except Exception as e:
        res["cpu18_ref"] = {"error": str(e)}
    res["private_gib_workset_gib"] = private_gib()
    res["memory_note"] = ("PrivateUsage 含 AMD OpenCL 为 device buffer 在 host 的 1:1 reserve"
                          "（clCreateBuffer 4GiB => PrivateUsage +4GiB，WorkingSet 不增，实测）。"
                          "物理 RAM 占用看 WorkingSet。")
    res["vram_gib"] = round(eng.vram_bytes / 2**30, 2)
    res["expert_upload_mib_total"] = round(eng.expert_upload_bytes / 2**20, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["gate", "bench", "all"])
    ap.add_argument("--expert-slots", type=int, default=2600)
    ap.add_argument("--n-steps", type=int, default=30)
    args = ap.parse_args()
    eng = ResidentEngine(expert_slots=args.expert_slots)
    R = {"scope": "整步驻留 OpenCL 引擎：int8权重直传+状态留卡+专家LRU，对拍int8同源参照",
         "engine": {"expert_slots": args.expert_slots, "kv_cap": eng.kv_cap,
                    "init_s": eng.init_seconds},
         "t0": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.stage in ("gate", "all"):
        R["gate"] = stage_gate(eng)
        _save(R)
    if args.stage in ("bench", "all"):
        R["bench"] = stage_bench(eng, args.n_steps)
        _save(R)
    R["done_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save(R)
    print("DONE ->", OUT, flush=True)


def _save(R):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()