"""配置。S0：d=256、8 层 GGGAGGGA；第 2、5 层的 FFN 是全模型共享一张值表的稀疏键值记忆。
S1 放大 d、heads、ffn、词表、窗口即可，结构不变。设计见 D:\\研究\\08、09、10 号代码级文档。"""
from dataclasses import dataclass


@dataclass
class Config:
    vocab_size: int = 8192
    d: int = 256
    pattern: str = "GGGAGGGA"      # G = 门控 delta（快权重，时间尺度逐层变长）；A = 滑窗注意力 + 读记忆（每条借回的单独做注意力再加权融合）
    heads: int = 4
    dk: int = 64                   # delta 的 key 维、注意力的头维
    dv: int = 64
    ffn: int = 768
    conv_k: int = 4
    chunk: int = 64                # delta 的分块长度
    hl_base: float = 4.0           # 第 r 个 G 层各头的初始半衰期在 [hl_base^r, hl_base^(r+1)] 个 token
    window_max: int = 256          # 工作窗上限（0 = 不设上限：注意力看全部历史，长上下文由库/GDN 分担）
    window_train: tuple = (64, 128, 256)
    n_sink: int = 1
    # ---- 原语接口扩展（50 号缺点修复；默认值 = 旧行为，S0/S1 不变）----
    untied: bool = False           # True = 独立输出头 out（读 emb / 写 out 分开；源实测两者行 cos≈0.008，绑定是表达缺陷）
    kv_heads: int = 0              # A 层 KV 头数（GQA；0 = heads，MHA 旧行为）
    rope_dims: int = 0             # 只旋转每头前 rope_dims 维，(i, i+dims/2) 配对（部分 RoPE；0 = 全维旧行为）
    rope_base: float = 10000.0
    attn_gate: bool = False        # A 层输出门 out·sigmoid(wg x)（源注意力原语的一部分）
    gdn_kv_heads: int = 0          # G 层 k/q 头数（v 头 = gdn_heads，k 头 h % kv_heads 广播；0 = gdn_heads 旧行为）
    gdn_heads: int = 0             # G 层 v 头数（0 = heads 旧行为；编译身体 G/A 头几何不同，逐类分开）
    gdn_dk: int = 0                # G 层 key 维（0 = dk 旧行为）
    gdn_dv: int = 0                # G 层 value 维（0 = dv 旧行为）
    gdn_zero_decay: bool = False   # True = 每头可学衰减开关 a_scale（0 = 永不衰减头；源 960 头中 57 头 A=0）
    gdn_eps: float = 1e-12         # q/k 归一 eps（默认 = 旧 F.normalize 行为；编译时设 1e-6 源语义）
    gdn_eps_in_sqrt: bool = False  # True = eps 加在平方和内再开根（源语义）；False = 旧 clamp 语义
    res_mult: int = 1              # 残差流宽度倍数：d_res = d·res_mult（多流坐标拼接；1 = 单流旧行为）
    res_streams: int = 1           # 残差流条数（HC 读门按条 RMS/门控；res_mult>1 时 = res_mult）
    pkm_tau: float = 1.0           # 读值 softmax 温度（match/tau；<1 锐化。写律编译的关联需要高保真读值）
    card_dim: int = 256
    card_q: float = 32.0           # 卡和钥匙的 int8 量化比例
    k_ret: int = 2                 # 每轮借几条（0 层的句子各带下一句）
    ret_rounds: int = 2            # 找几轮：第 2 轮拿第 1 轮借回的东西没解释掉的部分再找
    cand_m: int = 64               # 先按点积取 M 个候选，再加偏置重排
    n_ident: int = 2               # 身份槽数
    ev_fetch_cap: int = 16         # 事件内按位置直取细节的上限（最近优先；0 = 关，逐位等于没有这个机制，17 号 §2）
    unit_cap: int = 64             # 一句最长多少 token
    min_gap: int = 8               # 两次找之间至少隔多少 token（<自> 例外）
    fan: int = 8                   # 每 fan 条收成上一层一条
    n_levels: int = 3              # 句 / 段 / 事
    age_buckets: int = 24
    sal_buckets: int = 8
    gumbel_tau: float = 1.0
    pkm_layers: tuple = (2, 5)     # 哪几个块的 FFN 换成稀疏键值记忆（必须在下层之上）
    pkm_sub: int = 512             # 每组半键数；格子数 = pkm_sub²
    pkm_heads: int = 2
    pkm_k: int = 32
    pkm_dq: int = 128              # 查询维 = 值维的一半（Memory Layers at Scale）
    pkm_lr_mult: float = 4.0       # 预训练时值表的学习率倍数（PKM：1e-3 对 2.5e-4）
    pkm_explore: float = 0.1       # 训练时给没用过的格子一点优先权（加成 = explore/(1+使用次数)，用过就降），只在训练生效
    # ---- 52 号：保旧内生于架构（成熟性调制写入 + 新经历流新格）。默认 None/False = 旧行为，逐位不变。----
    pkm_maturity_u0: float = None  # σ(usage)=1/(1+(usage/u0)^p) 的 u0；None = 不调制（旧行为）
    pkm_maturity_p: float = 1.0    # σ 的幂 p（架构常数，一次测量定，不扫）
    pkm_grow_tau: float = None     # 句级 match q25 低于 τ ⇒ 新经历 ⇒ grow 新格；None = 不自动生长
    pkm_grow_step: int = 0         # 每次自动生长半键增量（n_new = n + step）；0 = 不自动生长
    pkm_grow_max: int = 0          # 自动生长半键上限（防格爆炸）；0 = 无上限
    gdn_maturity: bool = False     # GDN delta 的 β_eff = β·σ(键方向写入累积)；False = 旧行为
    gdn_maturity_u0: float = 1.0   # GDN 键成熟度 u0（写入累积范数，一次测量定）
    gdn_maturity_p: float = 1.0

    @property
    def n_layers(self):
        return len(self.pattern)

    @property
    def n_lo(self):                # 下层 = 前 2 层，必须是 G：因果、不读会变的东西，所以库里的卡和激活一生有效
        return 2

    @property
    def d_res(self):               # 残差流宽度（原语内部维度仍是 d；res_mult>1 时经 HC 读门/写回进出）
        return self.d * self.res_mult


S0 = Config()
S1 = Config(vocab_size=16384, d=512, heads=8, ffn=1536, window_max=512, window_train=(128, 256, 512))

# 第一个验证模型（18 号定案，负责人 2026-12-02 拍板）：d256 的身子 + 2×128 的分辨率 + 32k BPE。
# 早期速度比字符级慢 3%，为以后 d512+ 和训练后期留余地；第一个模型只验证机制，不追求成品对话。
VALIDATION = Config(vocab_size=32284, d=256, heads=2, dk=128, dv=128, ffn=768,
                    window_max=256, window_train=(64, 128, 256), card_dim=256,
                    pkm_sub=128, pkm_dq=128)
