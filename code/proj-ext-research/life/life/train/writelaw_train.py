"""写律训练器：对 LifeModel 从零训练。前向-only，不改模型、不改现有训练代码。

实现拆成 `life/train/writelaw/` 下的四个小模块：

    linalg.py    最小二乘内核：Gram 累积在设备上（fp32），小正规方程搬主机用 fp64 精确解；步长线搜索
    capture.py   在真实前向里被动取量（钩子不改输出），按模型同式重算 SWA 注意力权重
    solvers.py   逐块求解：输出侧线性映射、输入侧映射（FFN w1·w2、PKM 值表、GDN/SWA 的 wv）
    driver.py    读出层求解、一个 chunk 的全部求解、训练主循环、自检

## 写律怎么当训练器

写律 W = V·K⁺ 解的是「给定输入激活 K、目标输出 V，这张线性映射最小二乘意义下该是多少」。
从零训练要补三件事：

1. **目标从哪来。** 残差网络 x_{l+1} = x_l + F_l(x_l)，读出是 fnorm(x_L)·Eᵀ。给定读出 E，
   状态该去的方向是 n* = pinv(E)·onehot(y)（E 作用上去最接近 one-hot 的最小范数状态）。
   误差 r = rms(x_L)·(n* − fnorm(x_L))。残差流是恒等映射，**每层输出该补的量就是同一个 r**；
   自顶向下逐块做，上一块实际补了多少下一块的目标就减掉多少。
2. **层内怎么分。** 输出侧映射（GDN wo / SWA wo / MemRead wo / FFN w3 / PKM w2）对块输出相加，
   各自用「自己的键」解 ΔW = r·K⁺。输入侧映射（FFN w1·w2、GDN/SWA wv、PKM 值表）先把块的目标
   经右逆 W⁺ 拉回到自己的输出，再解。
3. **非线性与时间混合。** 逐元素非线性用最小范数 Gauss-Newton 一步；时间混合不是「位置独立」的：
   GDN 的 o(t) = Σ_{s≤t} a(t,s)·v(s) 对 v 严格线性（给定 q,k,β,g），所以 wv 的键是 o 对 wv 的雅可比。

**每一步的步长由函数自己的响应定**（`linalg.quad_step` 一维线搜索）：按 1、½ 走一遍看函数实际交付了多少，
过冲就缩短，不如不动就不动。线性步（输出侧）线搜索必给 1；非线性步（过 silu、换键）靠它防过冲。

## 已知坑：K/V 投影还要服务未来位置

`vkey` 三个取值：
  · naive     位置独立：把这一层当成逐位置 MLP，只管自己这个位置的输出。用来量这个坑。
  · effective 根修。键 = o(t) 对 wv 的雅可比：SWA 是 Σ_s a(t,s)·xn(s)；GDN 是 Σ_s a(t,s)·silu'(p(s))·xc(s)，
              一个 chunk 的窗口接成一条序列，状态跨窗口带。
  · none      不解 wv。

路由参数（wq/wk、门、衰减、卷积、PKM 的半键与房间门、建卡头）决定 a(t,s) 本身，
**没有逐位置目标可言**，写律给不出闭式解：它们停在随机初始化。这一点在报告里单列，不算「跑通」。

## 设备

同一份代码在 CPU 和 DML 上都能跑：前向、Gram 累积、算子作用、gather/index_add 全部留在设备上；
**只有线性求解这一步（几百见方的小正规方程）搬到主机用 fp64**——fp32 解不了条件数 1e4 以上的方程
（实测共轭梯度跑满 m 步残差仍大于 1），而 DML 既没有 fp64 也没有 linalg.solve。这是对「全程在显卡上」的一条偏离，
原因与代价（实测毫秒级）在报告里单列。小配置 CPU 更快时可临时用 CPU 跑。

## 用法

    from life.train.writelaw_train import train_writelaw, selftest
    hist = train_writelaw(model, source, T=128, total_tokens=2_000_000, windows_per_chunk=32)
    selftest()        # 钩子取量对拍、逐个求解器预测/实测、一个 chunk 上损失确实降
"""
from life.train.writelaw.driver import (DEFAULT_OPT, eval_ce, readout_solve, replay_ce, selftest, solve_chunk,
                                        train_writelaw)
from life.train.writelaw.linalg import gram, host_solve, quad_step, right_inv, solve_ls

__all__ = ["DEFAULT_OPT", "eval_ce", "gram", "host_solve", "quad_step", "readout_solve", "replay_ce",
           "right_inv", "selftest", "solve_chunk", "solve_ls", "train_writelaw"]

if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
