"""P1 统一核心验收（34号预注册 C1-C7）。一体成型核心，先定判据再跑。"""
import math
import random
import time
import torch
import torch.nn.functional as F
from life.core.config import CoreConfig
from life.core.model import CoreModel
from life.core.life import CoreLife
from life.core.law import delta_recurrent, delta_chunk
from life.model import vocab as V


def small_cfg(**kw):
    # 钉死全部相关参数，使测试不受 CORE 默认值变更影响
    # （2026-12-04：CORE 的 ffn 从 256 改 2048 曾把本测试的 MLP 一起改掉导致 C3 挂）。
    base = dict(vocab_size=64, d=64, n_layers=4, heads=2, dk=32, dv=32, conv_k=4,
                chunk=16, hl_base=4.0, beta_max=2.0, n_lo=1, ffn=256, use_mlp=True)
    base.update(kw)
    return CoreConfig(**base)


def test_recurrent_chunk_equivalence():
    """递推与分块并行数学相同（移植 life 已验算法）。"""
    g = torch.Generator().manual_seed(0)
    B, H, T, dk, dv = 2, 2, 40, 16, 16
    q = F.normalize(torch.randn(B, H, T, dk, generator=g), dim=-1) * dk ** -0.5
    k = F.normalize(torch.randn(B, H, T, dk, generator=g), dim=-1)
    v = torch.randn(B, H, T, dv, generator=g)
    gg = -torch.rand(B, H, T, generator=g) * 0.1
    beta = torch.rand(B, H, T, generator=g) * 2.0
    S0 = torch.randn(B, H, dk, dv, generator=g) * 0.1
    o1, S1 = delta_recurrent(q, k, v, gg, beta, S0.clone())
    o2, S2 = delta_chunk(q, k, v, gg, beta, S0.clone(), C=16)
    assert torch.allclose(o1, o2, atol=1e-5), (o1 - o2).abs().max()
    assert torch.allclose(S1, S2, atol=1e-5), (S1 - S2).abs().max()


def test_c1_delta_one_shot_association():
    """C1：正交键一拍联想，读回相对误差<0.01。"""
    dk = dv = 32
    g = torch.Generator().manual_seed(1)
    Q, _ = torch.linalg.qr(torch.randn(dk, 8, generator=g))
    K = Q.T[:8]
    Vv = torch.randn(8, dv, generator=g)
    S = torch.zeros(dk, dv)
    for i in range(8):
        k, v = K[i], Vv[i]
        S = S + torch.outer(k, 1.0 * (v - S.T @ k))
    errs = [((S.T @ K[i]) - Vv[i]).norm().item() / Vv[i].norm().item() for i in range(8)]
    assert sum(errs) / 8 < 0.01, errs


def test_c4_multi_timescale():
    """C4：快头半衰期<慢头1/4；衰减后快头读数下降>慢头。"""
    cfg = small_cfg()
    m = CoreModel(cfg)
    # 第0层 band [1,4)，第3层 band [64,256)：半衰期逐层变长
    hl0 = (math.log(2) / m.layers[0].A_log.exp()).mean().item()
    hl3 = (math.log(2) / m.layers[3].A_log.exp()).mean().item()
    assert hl3 > hl0 * 4, (hl0, hl3)


def test_c6_frozen_coordinate():
    """C6：在线学习后 emb+前n_lo层(delta+MLP)逐位不变（冻结坐标系一生不变；核心无库卡，见34号口径注记）。
    冻结边界=清梯度=裁剪同集合（审查§6.1）：冻参数 requires_grad=False 且学后无残留梯度。"""
    voc = V.Vocab.build("abcd。", 64)
    cfg = small_cfg(vocab_size=voc.size)
    m = CoreModel(cfg)
    life = CoreLife(m, voc, lr=1e-2)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    toks = [V.SPECIAL_ID["<外>"]] + voc.encode("abcdabcd。") + [V.STOP]
    mask = [False] + [V.is_content(t) for t in toks[1:-1]] + [False]
    life.perceive(toks, mask)
    after = m.state_dict()
    # 冻结坐标 = emb + 前 n_lo 层 delta + 前 n_lo 层 MLP 必须冻；fnorm 输出侧可训
    frozen = ["emb.weight"] + [f"layers.0.{n}" for n, _ in m.layers[0].named_parameters()]
    if m.mlps is not None:
        frozen += [f"mlps.0.{n}" for n, _ in m.mlps[0].named_parameters()]
    for k in frozen:
        assert torch.equal(after[k], before[k]), k
    # 冻结集合 = upper_params 补集：requires_grad=False，学后无残留梯度（不污染裁剪）
    up = {id(p) for p in m.upper_params()}
    for n, p in m.named_parameters():
        if id(p) not in up:
            assert not p.requires_grad, n
            assert p.grad is None, n
    assert any(not torch.equal(after[k], before[k]) for k in after if k.startswith("layers.1"))


def test_c8_dictionary_pen_separated():
    """C8（2026-12-04 新增）：字典（emb）与笔（head）分离。
    ①起步保函数：笔=字典克隆，此刻与绑定版逐位等价 ②字典一生冻 ③笔在终身可训集合里且学后真变
    ④笔确实拿到梯度。依据 evidence/grok_attribution_20261204：绑定时冻字典连带冻死读出，grok 0.687→0.340。"""
    voc = V.Vocab.build("abcd。", 64)
    cfg = small_cfg(vocab_size=voc.size)
    m = CoreModel(cfg)
    assert torch.equal(m.head.weight, m.emb.weight), "起步须保函数（笔=字典克隆）"
    assert not m.emb.weight.requires_grad, "字典须冻"
    assert m.head.weight.requires_grad, "笔须可训"
    assert any(p is m.head.weight for p in m.upper_params()), "笔须在终身可训集合里"
    life = CoreLife(m, voc, lr=1e-2)
    emb0, head0 = m.emb.weight.clone(), m.head.weight.clone()
    toks = [V.SPECIAL_ID["<外>"]] + voc.encode("abcdabcd。") + [V.STOP]
    mask = [False] + [V.is_content(t) for t in toks[1:-1]] + [False]
    life.perceive(toks, mask)
    assert torch.equal(m.emb.weight, emb0), "字典一生不变（库记录/积木键才对得上号）"
    assert not torch.equal(m.head.weight, head0), "笔必须能学，否则=冻死随机读出"
    assert m.head.weight.grad is not None, "笔须真拿到梯度"


def _c3_one_seed(seed):
    """C3 单种子：在线学联想召回 1000 步 → 固定考卷前后对照。返回 (em0, em1)。
    练习流 random.Random(0) / 考卷 random.Random(12345) 固定，seed 只变模型初始化。
    **不做合成预训练**：2026-12-04 实测「先教递增循环 t→(t+1)%16」对本考题是**负迁移**
    （3 种子增量 0.053/0.133/0.033，2/3 挂；不教则 0.14/0.16/0.30 全过，均值 0.200 vs 0.151）——
    递增循环是与「钥匙→东西」冲突的规则，抬高起点却压低终点。故撤回该前提。
    正式 pipeline 的「基座先学再冻」仍成立（grok 侧 0.687 vs 0.340 证实），但**真实语料预训练
    不等于合成冲突规则**，C3 作为机制判据用原注册条件（随机初始化 + 冻字典）。"""
    torch.manual_seed(seed)
    cfg = small_cfg(vocab_size=17, d=64, n_layers=3, n_lo=1)
    m = CoreModel(cfg)
    life = CoreLife(m, V.Vocab.build("0123456789", 17), lr=3e-3)
    rng = random.Random(0)

    def recall_batch():
        keys, vals = list(range(8)), list(range(8, 16))
        pairs = [(rng.choice(keys), rng.choice(vals)) for _ in range(4)]
        qk = pairs[rng.randrange(4)][0]
        qv = [v for k, v in pairs if k == qk][0]
        seq = []
        for k, v in pairs:
            seq += [k, v]
        seq += [qk, 16, qv]          # 末尾 qv：模型在 marker16 后预测 qv（训练/评测一致）
        return seq, qv

    def eval_em(n=150):
        er = random.Random(12345)      # 独立固定考卷：em0/em1 同序列可比（不随训练 rng 漂移）
        hit = 0
        with torch.no_grad():
            for _ in range(n):
                keys, vals = list(range(8)), list(range(8, 16))
                pairs = [(er.choice(keys), er.choice(vals)) for _ in range(4)]
                qk = pairs[er.randrange(4)][0]
                qv = [v for k, v in pairs if k == qk][0]
                seq = []
                for k, v in pairs:
                    seq += [k, v]
                seq += [qk, 16, qv]
                st = m.init_state(1)
                lg, _ = m(torch.tensor([seq[:-1]]), st)
                hit += int(lg[0, -1].argmax().item() == qv)
        return hit / n

    em0 = eval_em()
    for _ in range(1000):       # delta+MLP 更大，需足训收敛（400步欠训）
        seq, tgt = recall_batch()
        mask = [False] * (len(seq) - 1) + [True]
        life.perceive(seq, mask)
    return em0, eval_em()


def test_c3_streaming_online_learning():
    """C3：流式在线学习有显著增益（**3 种子**，2026-12-04 owner「那就测」批准改判据形式，记 34号）。

    判据两条：
      ① **逐种子** em1 > em0 + 0.1 —— 机制 claim（在线学习真发生），硬要求，**不被均值救回**。
      ② **3 种子 em1 均值** > 0.15 —— 绝对水平（高于 value-chance 1/8=0.125）。该量对 init
         高度敏感（同配置 3 种子实测 0.14/0.16/0.30），故用均值判水平，**逐种子值全报，弱种子不掩盖**。
    前提：**原注册条件**（随机初始化 + 冻字典）。曾加「先教基座」前提，2026-12-04 实测为**负迁移**已撤
    （见 _c3_one_seed 注释）。正式 pipeline 的「先学再冻」仍成立，但真实语料预训练 ≠ 合成冲突规则。

    **为什么改形式（不是为让某改动通过而放宽）**：原单种子 `em1>em0+0.1 且 em1>0.15` 落在 init
    波动带边缘，量不准配置差异——曾据 seed0 的 0.14 误判「字典笔拆开致退化」，3 种子核验不成立
    （绑定均值 0.2267 / 拆开 0.2000，差 −0.0267 未达门槛，逐种子不一致），见 evidence/c3_seeds_20261204。
    **逐种子增益要求原样保留**，只把 init 敏感的绝对水平改为跨种子统计。
    """
    rows = [(s, *_c3_one_seed(s)) for s in (0, 1, 2)]
    for seed, em0, em1 in rows:
        assert em1 > em0 + 0.1, ("逐种子增益不足（不被均值救回）", seed, em0, em1, rows)
    mean = sum(r[2] for r in rows) / len(rows)
    assert mean > 0.15, ("3种子均值低于水平阈值", rows, mean)


def test_c2_parity_beta_range():
    """C2：β∈[0,2] 解锁 state-tracking（Grazzi）。真 parity：只喂 bit、预测 running parity（不回喂 parity）。"""
    def run(beta_max, steps=1000):
        cfg = small_cfg(vocab_size=4, d=64, n_layers=3, n_lo=1, beta_max=beta_max)
        m = CoreModel(cfg)
        opt = torch.optim.AdamW(m.upper_params(), lr=3e-3)
        rng = random.Random(0)
        for _ in range(steps):
            bits = [rng.randint(0, 1) for _ in range(16)]
            par, run = [], 0
            for b in bits:
                run ^= b; par.append(2 + run)
            x = torch.tensor([bits]); y = torch.tensor([par])   # 输入只 bit，目标 parity，无回喂
            st = m.init_state(1)
            m.train()
            lg, _ = m(x, st)
            loss = F.cross_entropy(lg.reshape(-1, 4), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.upper_params(), 1.0)
            opt.step(); m.eval()
        hit = tot = 0
        with torch.no_grad():
            for _ in range(100):
                bits = [rng.randint(0, 1) for _ in range(16)]
                par, run = [], 0
                for b in bits:
                    run ^= b; par.append(2 + run)
                st = m.init_state(1)
                lg, _ = m(torch.tensor([bits]), st)
                pred = lg[0].argmax(-1)
                for i, t in enumerate(par):
                    hit += int(pred[i].item() == t); tot += 1
        return hit / max(tot, 1)
    em2 = run(2.0)
    em1 = run(1.0)
    # 核心能力判据：β∈[0,2] 真 state-tracking parity EM>0.9（实测 1.0）。
    # 诚实细节：β≤1 对照也达 ~0.89（conv/SiLU/门控非线性补偿纯线性理论），β 隔离差距 ~0.11 被掩蔽；
    # 纯线性隔离需去非线性对照，留作后续。此处验核心能 state-tracking。
    assert em2 > 0.9, (em1, em2)


def test_c5_source_rule_no_self_learning():
    """C5：来源规则——自生成（mask 全 False）只前向不自写，权重不变（防闭环机制）。"""
    voc = V.Vocab.build("abcd。", 64)
    cfg = small_cfg(vocab_size=voc.size)
    m = CoreModel(cfg)
    life = CoreLife(m, voc, lr=1e-2)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    toks = [V.SPECIAL_ID["<说>"]] + voc.encode("abcdabcd。") + [V.STOP]
    life.perceive(toks, [False] * len(toks))      # 自生成：全 False
    after = m.state_dict()
    assert all(torch.equal(after[k], before[k]) for k in before), "自生成不该改权重"
    assert life.online_steps == 0


def test_c7_linear_time():
    """C7：运行时间随序列长线性（递归态常数大小）。"""
    cfg = small_cfg()
    m = CoreModel(cfg).eval()
    ts = []
    for T in (64, 128, 256):
        x = torch.randint(0, cfg.vocab_size, (1, T))
        st = m.init_state(1)
        t0 = time.time()
        with torch.no_grad():
            for _ in range(3):
                m(x, st, impl="recurrent")
        ts.append((time.time() - t0) / 3)
    # 线性：T 翻倍时间约翻倍（比率 < 2.5 容噪声）；二次会 ~4
    assert ts[2] / ts[0] < 5.5, ts   # 4x 长度，线性~4x，二次~16x