"""统一核心配置（极简旋钮，守架构简）。数学根据 30号 §6.1 + 33号修正。
成品=essential 4+1：delta+MLP（去onorm）+交错重放+接地/来源/冻结+单一CE。
证伪/多余已砍：容差死区/硬剪/稀疏top-k/分裂/prox（组合方向转FOMAML跨经历，归档保留）。"""
from dataclasses import dataclass


@dataclass
class CoreConfig:
    vocab_size: int = 32284
    d: int = 1024
    n_layers: int = 8
    heads: int = 8
    dk: int = 128                      # delta key 维（"细靠头维不靠 d"，18号）
    dv: int = 128                      # delta value 维
    conv_k: int = 4                    # 短卷积（局部上下文；消融证必需，去掉 0.921→0.079）
    chunk: int = 64                    # delta 分块并行长度（融合 tri_inv 核共享内存 c×c，64→16KB，上限受 32KB 限）
    hl_base: float = 4.0               # 第 r 层各头初始半衰期 ∈ [hl_base^r, hl_base^(r+1)] token
    beta_max: float = 2.0              # Grazzi ICLR25：β∈[0,2] 负特征值解锁 state-tracking/parity
    n_lo: int = 0                      # 只冻 emb（字典）。40号 §三：冻下层必要性未验（与重放同为防遗忘手段、贡献未分离），故不冻
    use_mlp: bool = True               # delta+MLP：MLP 非线性基质制造规则电路（方向有理论支撑，幅度属噪声见40号）
    ffn: int = 2048                    # MLP 隐层维 = 2d

    @property
    def n_hi(self):
        return self.n_layers - self.n_lo


# 定案（2026-12-04 owner「就这个了，上线够了」）：d1024/8层/8头/dk=dv=128/ffn2048/chunk64。
# 依据：16GB RX6800XT 实测能跑 B32 的最大档，1193 tok/s（CPU 918）；d1536(170M) B32 爆显存。
# 参数量：数学词表(23) 75.8M；语言词表(32284) ≈109M。
# 与 life_rs/src/main.rs 默认同构。旧默认 d256/6层/ffn256 见 archive/doc_backup_20261204_字典笔分离/。
CORE = CoreConfig()