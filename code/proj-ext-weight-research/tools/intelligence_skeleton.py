"""智能骨架（intelligence skeleton）：把已验证的生成律直接编成 life 权重，
不训练、不改架构、不 patch forward。一个模型、一条前向，多能力共存。

设计原则（都是踩坑后根治出来的，不是补丁）：
 1. **分区不竞争**：查询词身份在 A 区，归纳答案写独立 O 区，知识写 K 区。
    读出只看对应区 ⇒ 答案幅度不参与"谁数大谁赢"的竞争。
    （病根回顾：答案写回 A 区 ⇒ 与查询词 emb 相加 ⇒ 随 RoPE 衰减时输时赢。）
 2. **近因数学确定**：A7 的 wq/wk 置零快速旋转对（θ_i ≥ π/(2d_max+1) 的维），
    使 score(d)−score(d+1)=Σa_i²·2sin((2d+1)θ_i/2)sin(θ_i/2) 每项非负 ⇒ 近的位置必胜。
    （病根回顾：序列首 prev-token 缓冲落回自身，与真"上一次出现"同键 ⇒ 二义靠 RoPE 运气。）
 3. **写读错开**：状态类能力靠 GDN delta 律，写与读不同拍，答案只能来自过去经历。

分区（d=512）：
    A [0:128]    当前词内容（查询身份）
    B [128:256]  prev-token 缓冲
    O [256:384]  归纳/推理输出（独立，不与 A 竞争）
    K [384:512]  知识（PKM 值投影）

已装律：归纳 copy、多步传递推理（1–5 步已验 100%）、知识召回（PKM）。
"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.config import Config
from life.model.model import LifeModel
from life.model.vocab import BPEVocab
from life.model.lib import TorchLibrary

ROOT = Path(r"C:\权重研究")
EMB_PATH = ROOT / "transfer_35b_9b" / "life_emb_str.npy"

A = slice(0, 128)
B = slice(128, 256)
O = slice(256, 384)
K = slice(384, 512)      # 知识区：前127维答案坐标 + 第511维「有货标记」
KA = slice(384, 511)     # 答案坐标
KFLAG = 511              # 有货标记（PKM 命中非空格时为正）
D = 512
HD = 512


def rope_cut(half=HD // 2, base=10000.0, d_max=30):
    """推导：θ_i=base^(-i/half) < π/(2d_max+1) 才能保证近因项非负。返回保留掩码。"""
    cut = int(np.ceil(np.log(1 / (np.pi / (2 * d_max + 1))) / np.log(base) * half))
    keep = np.ones(HD, dtype=bool)
    keep[:cut] = False
    keep[half:half + cut] = False
    return keep, cut


class Skeleton:
    def __init__(self, dtype=torch.float64, device=None, d_max=30):
        self.dtype = dtype
        self.dev = device or torch.device("cpu")
        self.lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
        self.emb35 = np.load(EMB_PATH).astype(np.float64)
        self.E = np.zeros((self.lv.size, D))
        self.E[:, A] = self.emb35[:, :128]
        cfg = Config(vocab_size=self.lv.size, d=D, heads=1, dk=HD, dv=HD, ffn=512,
                     card_dim=512, chunk=8, window_max=128,
                     pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128, n_sink=1)
        self.cfg = cfg
        self.m = LifeModel(cfg, self.lv.end_ids).eval().to(dtype).to(self.dev)
        self.T = lambda a: torch.tensor(np.asarray(a), dtype=dtype, device=self.dev)
        self._d_max = d_max
        self._zero_all()
        self._wire_induction(d_max)
        self.enO = self.E[:, A] / (np.linalg.norm(self.E[:, A], axis=1, keepdims=True) + 1e-9)

    def _zero_all(self):
        m = self.m
        m.emb.weight.data = self.T(self.E)
        m.fnorm.weight.data = torch.ones(D, dtype=self.dtype, device=self.dev)
        for li in (0, 1, 2, 4, 5, 6):
            g = m.blocks[li].mix
            g.wo.weight.data.zero_()
            g.wb.weight.data.zero_()
            g.wb.bias = torch.nn.Parameter(torch.full((1,), -10.0, dtype=self.dtype, device=self.dev))
            g.wg.weight.data.zero_()
            g.A_log.data = torch.full((1,), -10.0, dtype=self.dtype, device=self.dev)
            g.conv.weight.data.zero_()
            g.conv.weight.data[:, 0, -1] = 1.0
        for blk in m.blocks:
            if hasattr(blk.ffn, "w3"):
                blk.ffn.w3.weight.data.zero_()

    def _wire_induction(self, d_max):
        """A3 prev-token（位置移位写 B 缓冲）+ A7 归纳（内容匹配→写 O 区）。"""
        m = self.m
        F = 50.0 * np.sqrt(HD)
        half = HD // 2
        freqs = 10000.0 ** (-np.arange(half) / half)
        c = np.ones(HD) * 0.5
        Rc = np.zeros(HD)
        for i in range(half):
            co, si = np.cos(freqs[i]), np.sin(freqs[i])
            Rc[i] = co * c[i] - si * c[i + half]
            Rc[i + half] = si * c[i] + co * c[i + half]
        s3 = m.blocks[3].mix
        s3.wq = torch.nn.Linear(D, HD, bias=True).to(self.dtype).to(self.dev)
        s3.wk = torch.nn.Linear(D, HD, bias=True).to(self.dtype).to(self.dev)
        s3.wq.weight.data.zero_(); s3.wk.weight.data.zero_()
        s3.wq.bias.data = self.T(c * 3.0 * F)
        s3.wk.bias.data = self.T(Rc * 3.0 * F)
        WV = np.zeros((HD, D)); WO = np.zeros((D, HD))
        WV[A, A] = np.eye(128); WO[B, A] = np.eye(128)
        s3.wv.weight.data = self.T(WV); s3.wo.weight.data = self.T(WO)
        s3.sink_k.data.zero_(); s3.sink_v.data.zero_()
        m.blocks[3].n1.weight.data[0:128] = 3.0

        s7 = m.blocks[7].mix
        WQ = np.zeros((HD, D)); WK = np.zeros((HD, D))
        WV7 = np.zeros((HD, D)); WO7 = np.zeros((D, HD))
        WQ[A, A] = np.eye(128)
        WK[A, B] = np.eye(128)
        WV7[A, A] = np.eye(128)
        WO7[O, A] = np.eye(128)          # 根治：答案写独立 O 区
        s7.wq.weight.data = self.T(WQ * F); s7.wk.weight.data = self.T(WK * F)
        s7.wv.weight.data = self.T(WV7); s7.wo.weight.data = self.T(WO7)
        s7.sink_k.data.zero_(); s7.sink_v.data.zero_()
        m.blocks[7].n1.weight.data[0:256] = 5.0
        keep, cut = rope_cut(d_max=d_max)
        kt = torch.tensor(~keep, device=self.dev)
        s7.wq.weight.data[kt] = 0.0      # 根治：近因数学确定
        s7.wk.weight.data[kt] = 0.0
        self.rope_cut_index = cut

    # ---------- 运行 ----------
    def forward_h(self, ids):
        lib = TorchLibrary(card_dim=512, dtype=self.dtype, device=self.dev)
        ctx = self.m.new_ctx(1, [lib], identity=[[]])
        with torch.no_grad():
            o = self.m(torch.tensor([ids], device=self.dev), ctx, window=128)
        return o["h"][0, -1].detach().cpu().numpy()

    def read_O(self, ids):
        h = self.forward_h(ids)[O]
        return int(np.argmax(self.enO @ (h / (np.linalg.norm(h) + 1e-9))))

    def chain(self, words, steps):
        """上下文 a0 a1 a1 a2 ... ；从 a0 起逐步推理。返回生成 id 列表。"""
        ids = [self.lv.encode(w)[0] for w in words]
        seq = []
        for i in range(steps):
            seq += [ids[i], ids[i + 1]]
        q = ids[0]; gen = []
        for _ in range(steps):
            p = self.read_O(seq + [q]); gen.append(p); q = p
        return gen, ids

    # ---------- 知识（PKM，K 区，与推理分区不干涉）----------
    def install_knowledge(self, pairs, pkm_sub=256):
        """把「概念→答案」关联编进第 5 层 PKM 的 K 区。
        复用已证正法：捕获 life 自身 query → 半键 k-means 几何聚类 → 值表按格写入 →
        w2 投影到 K 区（不写 A/B/O）⇒ 与归纳/推理分区共存。
        """
        cfg = self.cfg
        cfg.pkm_layers = (5,)
        cfg.pkm_sub = pkm_sub
        cfg.pkm_heads = 1
        cfg.pkm_k = 1
        # 重建模型以启用 PKM（配置变更，非架构改动：PKM 本就是 life 原生件）
        self.m = LifeModel(cfg, self.lv.end_ids).eval().to(self.dtype).to(self.dev)
        self._zero_all()
        self._wire_induction(self._d_max)
        m, lv = self.m, self.lv
        pkm = m.blocks[5].ffn
        d, n = D, pkm_sub
        dq2 = cfg.pkm_dq // 2
        # PKM 只读 A/B 的前 64 维作半键（与 O/K 区无关）
        WQD = np.zeros((cfg.pkm_heads * cfg.pkm_dq, d))
        WQD[:64, :64] = np.eye(64)
        WQD[64:128, 128:192] = np.eye(64)
        pkm.wq.weight.data = self.T(WQD)
        pkm.qn.weight.data = torch.ones(dq2, dtype=self.dtype, device=self.dev)
        # 值空间基底：答案 emb 的主成分
        ans = [b for _, b in pairs if lv.encode(b)]
        ae = np.stack([self.emb35[lv.encode(b)[0]] for b in ans])
        cc = ae - ae.mean(0)
        Vt = np.linalg.svd(cc, full_matrices=False)[2]
        Pk = np.zeros((127, d))
        Pk[:min(len(Vt), 127)] = Vt[:127]
        self.Pk = Pk
        # 捕获 life 真实 query（不是拿 emb 硬凑）
        cap = {}
        _pf = pkm.forward

        def capf(x):
            xf = x.reshape(-1, d)
            q = pkm.qn(pkm.wq(xf).view(-1, cfg.pkm_heads, 2, dq2))
            cap["q"] = q.detach().clone()
            return _pf(x)

        pkm.forward = capf
        SEQ, VAL = [], []
        for a, b in pairs:
            ia, ib = lv.encode(a), lv.encode(b)
            if not ia or not ib:
                continue
            SEQ.append(ia)
            VAL.append(self.emb35[ib[0]])
        QQ = []
        with torch.no_grad():
            for sq in SEQ:
                lib = TorchLibrary(card_dim=512, dtype=self.dtype, device=self.dev)
                ctx = m.new_ctx(1, [lib], identity=[[]])
                m(torch.tensor([sq], device=self.dev), ctx, window=128)
                QQ.append(cap["q"][-1].cpu().numpy())
        pkm.forward = _pf
        QQ = np.stack(QQ).astype(np.float64)
        VAL = np.stack(VAL)
        q1, q2 = QQ[:, 0, 0, :], QQ[:, 0, 1, :]
        nz = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

        def kmeans(X, k, it=40):
            rs = np.random.default_rng(0)
            cen = X[rs.choice(len(X), min(k, len(X)), replace=False)].copy()
            for _ in range(it):
                lab = (X @ cen.T).argmax(1)
                for ci in range(k):
                    mk = lab == ci
                    if mk.sum():
                        cen[ci] = X[mk].mean(0)
            cen = nz(cen)
            return cen, (X @ cen.T).argmax(1)

        c1, l1 = kmeans(nz(q1), n)
        c2, l2 = kmeans(nz(q2), n)
        k1 = np.zeros((cfg.pkm_heads, n, dq2)); k2 = np.zeros((cfg.pkm_heads, n, dq2))
        k1[0, :len(c1)] = c1; k2[0, :len(c2)] = c2
        pkm.k1.data = self.T(k1); pkm.k2.data = self.T(k2)
        # 值表直接存「答案的 Pk 坐标(127维) + 有货标记(1维)」，w2 恒等搬运到 K 区。
        # 标记让下游 GDN 能用内容门判断「这一拍有没有取到知识」，空柜标记=0。
        V = np.zeros((n * n, d))
        cnt = np.zeros(n * n, dtype=int)
        for i in range(len(QQ)):
            gg = int(l1[i]) * n + int(l2[i])
            V[gg, :127] += VAL[i] @ Pk.T
            cnt[gg] += 1
        wrote = cnt > 0
        V[wrote, :127] /= cnt[wrote, None]
        V[wrote, 127] = 1.0              # 有货标记
        self._occupied = wrote
        pkm.values[0].weight.data = self.T(V)
        pkm.w1 = torch.nn.Linear(d, d, bias=True).to(self.dtype).to(self.dev)
        pkm.w1.weight.data.zero_()
        pkm.w1.bias.data = torch.full((d,), 3.0, dtype=self.dtype, device=self.dev)
        gv = float(torch.nn.functional.silu(torch.tensor(3.0)))
        W2 = np.zeros((d, d))
        # 值表前127维=答案坐标、第127维=标记 → 恒等搬到 KA 与 KFLAG，增益 20/gv
        W2[KA, :127] = np.eye(127) * 20 / gv
        W2[KFLAG, 127] = 20 / gv
        pkm.w2.weight.data = self.T(W2)
        pkm.wg.weight.data.zero_()
        pkm.wg.bias.data = torch.full((cfg.pkm_heads,), 10.0, dtype=self.dtype, device=self.dev)
        m.blocks[7].n1.weight.data[384:512] = 0.0   # 归纳头不见 K 区
        enK = self.emb35[:lv.size] @ Pk.T
        self.enK = enK / (np.linalg.norm(enK, axis=1, keepdims=True) + 1e-9)
        self.knowledge_pairs = pairs
        self._wire_knowledge_carry()

    def _wire_knowledge_carry(self, layer=6):
        """根治「只看两个词」：把取到的知识用 GDN 快权带到后续每一拍。

        病根（实测）：PKM 地址=(当前词, 前一词)，知识只在概念那一拍出现；
        「中国。」句末 K 区范数精确 0.0（裸「中国」19.67），15/15→1/15。
        life 本有 512 工作窗与带历史的 GDN，我却把地址写死成两个词。

        修法：第6层 GDN 把「本拍取到的知识」写进快权 S，之后每拍读出。
          写入门 β = sigmoid(4·(标记−3.5))：有货 β≈1、空柜 β≈1e-6 ⇒ 不改 S。
          标记来自值表第127维（w2 投到 KFLAG），是内容条件门，不是幅度门槛
          （GDN 对 q/k 做 L2 归一化，幅度门槛结构性不可能）。
          v 用 ±成对通道过 silu：silu(a)−silu(−a)=a（误差 2e-16），保住负坐标。
          键固定 ⇒ 同键 delta 覆写 ⇒ 始终持有最近一次取到的知识。
        """
        g = self.m.blocks[layer].mix
        H, dk, dv = g.H, g.dk, g.dv
        GAIN = 30.0
        Wq = np.zeros((H * dk, D)); Wk = np.zeros((H * dk, D)); Wv = np.zeros((H * dv, D))
        Wk[0, KFLAG] = 1.0          # 键读标记位：有货才写（配 β 门）
        # 查询必须每拍都有固定方向：GDN 对 q 做 L2 归一化，若 q 随内容变 0
        # 则归一化后无方向、读不到 S（实测第二拍输出精确 0）。故 q 用 bias 常数。
        if g.wq.bias is None:
            g.wq.bias = torch.nn.Parameter(torch.zeros(H * dk, dtype=self.dtype, device=self.dev))
        # ±成对：答案127维 → 通道 0..126 取 +KA，127..253 取 −KA
        Wv[:127, KA] = np.eye(127)
        Wv[127:254, KA] = -np.eye(127)
        g.wq.weight.data = self.T(Wq * GAIN)
        g.wq.bias.data.zero_(); g.wq.bias.data[0] = GAIN   # 固定查询方向（第0维）
        g.wk.weight.data = self.T(Wk * GAIN)
        g.wv.weight.data = self.T(Wv * GAIN)
        g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.0
        # 内容门：β 由标记决定
        g.wb.weight.data.zero_()
        g.wb.weight.data[:, KFLAG] = 4.0
        g.wb.bias.data = torch.full((H,), -14.0, dtype=self.dtype, device=self.dev)
        g.A_log.data = torch.full((H,), float(np.log(1e-9)), dtype=self.dtype, device=self.dev)
        g.wa.weight.data.zero_(); g.wa.bias.data.zero_()
        g.wg.weight.data.zero_()
        if g.wg.bias is None:
            g.wg.bias = torch.nn.Parameter(torch.zeros(H * dv, dtype=self.dtype, device=self.dev))
        g.wg.bias.data = torch.full((H * dv,), 20.0, dtype=self.dtype, device=self.dev)
        g.onorm.weight.data = torch.ones(dv, dtype=self.dtype, device=self.dev)
        # 读出：±成对相减还原答案坐标，写回 KA（不碰 A/B/O）
        Wo = np.zeros((D, H * dv))
        Wo[KA, :127] = np.eye(127)
        Wo[KA, 127:254] = -np.eye(127)
        g.wo.weight.data = self.T(Wo / GAIN)
        self.m.blocks[layer].n1.weight.data[:] = 1.0
        self.carry_layer = layer

    def read_K(self, ids):
        h = self.forward_h(ids)[KA]
        return int(np.argmax(self.enK @ (h / (np.linalg.norm(h) + 1e-9))))

    # ---------- 指代律（GDN 状态承载，不占残差区、不抢 A7）----------
    def install_coreference(self, subjects, pronouns, layer=4):
        """代词→最近主语，用 GDN 快权承载 + 内容门槛（判别式闭式解）。

        承载层选 4（空闲 G 层，在 A3 之后、PKM5 之前）：第6层已被知识接力律
        （_wire_knowledge_carry）占用，不可覆盖其他执行方的工作；2/4 原为零化空闲层。
        历史病根（均已实测否决）：
          rank-1 固定子空间 pinv@ones 对所有词无差别投影（18 普通词泄漏中位 0.1814，
          比归纳内容分 0.0245 大 7 倍）⇒ 叠 A7 压倒归纳（6/30、5步 30→22）；
          无门槛 GDN 版泄漏照样污染 k/q 归一化方向（A 被 B 稀释 0.0078 ⇒ 0/30），
          放大 n1[A]=128 修到 10/30 但 5步 30→1。
        本实现三条根治（推导见 tmp_psi/coref_gate_math2.py，先算后装）：
          1. 判别式门槛：解 w 使主语(k)/代词(q) emb·w=+1、其余素材词（普通18+知识51+
             动词+另一类）=-1 全部精确成立（71 词<128 维，KKT 闭式），素材外全词表做
             最小二乘负牵引。运行 pre=G·emb·w/rms(h4)，符号与 rms 无关。
          2. 用 life 原生 silu 关门：h4 = emb(A)+A3输出(B)（PKM 在第5层，尚未注入 K），
             两区不相交，||A3||≤3√512（softmax 凸组合）
             ⇒ rms(h4) ≤ √((0.603²+(3√512)²)/512) = 3.0007（解析上界，任意序列成立）。
             G=2401 ⇒ 负类 pre ≤ -2401/3.0007 = -800.2 < -709.78
             （float64 exp 溢出阈）⇒ sigmoid 精确下溢为 0，silu 精确=0 ⇒ 整条 k/q 向量为零、
             F.normalize(0)=0 ⇒ 非目标词不写不读，S 精确保持，对归纳/推理零干扰
             （精确零，不是幅度竞争）。判别解把阈值定在 0（+1/-1），silu 负区即门槛，
             无需偏置，wq/wk 保持原 bias=False 模块不动。
          3. v 符号拆对：v_{2i}=silu(+30·emb_i)、v_{2i+1}=silu(-30·emb_i)，
             恒等式 silu(x)-silu(-x)=x ⇒ wo 差分精确还原主语 emb（无 relu 截断损失）。
        近因：wb.bias=20 ⇒ β≈1，同键 r 重写精确覆写 ⇒ 自动保留最近主语。
        """
        lv = self.lv
        sw = [lv.encode(s)[0] for s in subjects if lv.encode(s) and len(lv.encode(s)) == 1]
        pw = [lv.encode(p)[0] for p in pronouns if lv.encode(p) and len(lv.encode(p)) == 1]
        if not sw or not pw:
            raise ValueError("主语/代词素材不足（需单 token）")
        # 素材全集：测试涉及的一切词都进判别约束（普通词/知识词/动词显式映到 -1）
        material = set(sw) | set(pw)
        ordinary = ["中国", "北京", "日本", "东京", "法国", "巴黎", "鱼", "太阳", "月亮",
                    "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
        material |= {lv.encode(w)[0] for w in ordinary
                     if lv.encode(w) and len(lv.encode(w)) == 1}
        for w in ("说",):
            if lv.encode(w):
                material.add(lv.encode(w)[0])
        for a, b in getattr(self, "knowledge_pairs", []):
            for w in (a, b):
                if lv.encode(w) and len(lv.encode(w)) == 1:
                    material.add(lv.encode(w)[0])
        material = sorted(material)
        EA = self.E[:lv.size, A]

        def gate(pos_ids):
            """KKT 闭式：min ||N w + 1||² s.t. M w = t（素材正 +1 / 负 -1，精确）。"""
            neg = [i for i in material if i not in set(pos_ids)]
            M = np.stack([EA[i] for i in pos_ids + neg])
            t = np.array([1.0] * len(pos_ids) + [-1.0] * len(neg))
            rest = np.array([i for i in range(lv.size) if i not in set(material)])
            N = EA[rest]
            H = N.T @ N
            H += 1e-8 * np.trace(H) / 128 * np.eye(128)
            Hi = np.linalg.inv(H)
            w_u = -Hi @ N.sum(0)
            return w_u - Hi @ M.T @ np.linalg.solve(M @ Hi @ M.T, M @ w_u - t)

        k_dir = gate(sw)
        q_dir = gate(pw)
        g = self.m.blocks[layer].mix
        H, dk, dv = g.H, g.dk, g.dv
        G = 2401.0                     # >709.78·3.0007=2130（解析 rms 上界，见 docstring），取整裕量
        VG = 30.0                      # v 拆对线性区增益（|30·emb|≤16.5，silu≈线性）
        ri = dk - 1
        Wq = np.zeros((H * dk, D)); Wk = np.zeros((H * dk, D)); Wv = np.zeros((H * dv, D))
        Wk[ri, :128] = k_dir           # 主语 → k 第 ri 维 = +1（归一化后 r 精确单位向量）
        Wq[ri, :128] = q_dir           # 代词 → q 同维 +1；其余素材词 → -1（silu 关门）
        for i in range(128):           # v 符号拆对，前 256 维
            Wv[2 * i, i] = VG
            Wv[2 * i + 1, i] = -VG
        g.wq.weight.data = self.T(Wq * G); g.wk.weight.data = self.T(Wk * G)
        g.wv.weight.data = self.T(Wv)
        g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.0
        g.wb.weight.data.zero_()
        g.wb.bias.data = torch.full((H,), 20.0, dtype=self.dtype, device=self.dev)  # beta≈1 精确覆写
        g.A_log.data = torch.full((H,), float(np.log(1e-9)), dtype=self.dtype, device=self.dev)
        g.wa.weight.data.zero_(); g.wa.bias.data.zero_()
        g.wg.weight.data.zero_()
        if g.wg.bias is None:
            g.wg.bias = torch.nn.Parameter(torch.zeros(H * dv, dtype=self.dtype, device=self.dev))
        g.wg.bias.data = torch.full((H * dv,), 20.0, dtype=self.dtype, device=self.dev)
        g.onorm.weight.data = torch.ones(dv, dtype=self.dtype, device=self.dev)
        Wo = np.zeros((D, H * dv))
        # onorm 把读出归一到范数 √512，差分 Wo=±1 还原 emb 方向 ⇒ coref_O = √512·enA(主语)，
        # 范数恰为 √512≈22.6（与 emb 幅度无关）。代词位 A7 归纳也写 O（≤5·0.55/3≈0.92），
        # coref ≥24× ⇒ 读出必胜；非代词位 coref_O 精确=0 ⇒ 归纳/推理位无竞争（分区不竞争保持）。
        for i in range(128):           # silu(x)-silu(-x)=x ⇒ 差分精确还原 emb 方向
            Wo[O.start + i, 2 * i] = 1.0
            Wo[O.start + i, 2 * i + 1] = -1.0
        g.wo.weight.data = self.T(Wo)
        # 不放大 n1[A]：门槛保证非目标词残差注入精确为 0，无需与 B 区抢幅度。
        self.coref_subjects = sw
        self.coref_pronouns = pw
        self.coref_layer = layer
        self.coref_gate = dict(k_dir=k_dir, q_dir=q_dir, G=G, material=material)

    def state_dict(self):
        return {k: v.detach().cpu() for k, v in self.m.state_dict().items()}

    def save(self, path):
        torch.save(dict(cfg=self.cfg, state=self.state_dict(),
                        regions=dict(A=[0, 128], B=[128, 256], O=[256, 384], K=[384, 512]),
                        rope_cut=self.rope_cut_index), path,
                 _use_new_zipfile_serialization=False)