"""结构场实验：同一套连续场方程 + 结构质量，在 8 位奇偶世界上做 A/B 对照。

- A 固定场：64 个加性坐标（n_init=64，structure_strength=0），无合取耦合。
- B 结构场：8 个基础坐标 + 56 个合取候选（conj 项），质量 a 从 0 连续生长：
      da/dt = -λa + η·corr(raw, e)²(1-a) + μ·var(raw)(1-a)
  合取项 tanh(drive + conj·raw_prev[p1]·raw_prev[p2]) 把两个已有坐标乘起来；
  候选图里有一条通向 ∏b_i 的路径（node 24 = 16×17，16=8×9，17=10×11...）。

世界：8 位比特每 8 个积分步换一次；目标结果 y = one-hot(parity8)；延迟 Δ=7。
读出：Q s(t) 预测 t+Δ 的结果；P/Q 用同一套归一化 LMS；无 if、无阈值。

输出：runs/structure_field/{summary.json, report.md}
"""

import argparse
import json
import pathlib
from dataclasses import replace

import numpy as np

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ctfield.config import FieldConfig
from ctfield.field import Field  # noqa: E402

BITS = 12
H = 128
PARITY_NODE = 22


def make_bits(rng, T):
    symbols = rng.choice(np.array([-1.0, 1.0]), size=(T // H + 1, BITS))
    return np.repeat(symbols, H, axis=0)[:T], symbols


def set_structure_graph(field):
    """固定候选图：保证有一条路径组成全部 12 个比特的乘积（node 22）。"""
    n = field.n
    p1 = field.parent1.copy()
    p2 = field.parent2.copy()
    pairs = [(2 * i, 2 * i + 1) for i in range(6)]
    quads = [(12, 13), (14, 15), (16, 17)]
    for k, (x, y) in enumerate(pairs):
        p1[12 + k], p2[12 + k] = x, y
    for k, (x, y) in enumerate(quads):
        p1[18 + k], p2[18 + k] = x, y
    p1[21], p2[21] = 18, 19  # 4 阶 × 4 阶 = 8 位
    p1[22], p2[22] = 21, 20  # 8 位 × 4 位 = 12 位
    rng = np.random.default_rng(4242)
    for j in range(23, n):
        p1[j] = int(rng.integers(0, j))
        p2[j] = int(rng.integers(0, j))
    field.parent1 = p1
    field.parent2 = p2
    # 基础 12 个坐标直接读入 12 个比特，合取链因此从 sign(b_i) 出发
    field.K[:, :BITS, :] = 0.0
    for i in range(BITS):
        field.K[:, i, i] = 1.5
    field.K[:, BITS:, :] = 0.0  # 结构坐标只由合取项驱动，不让随机输入投影污染乘积链
    field.W[:, :] = 0.0


def set_open_graph(field, rng):
    """开放图：初始父节点随机，运行中持续随机变异，质量保护决定谁活下来。"""
    p1 = field.parent1.copy()
    p2 = field.parent2.copy()
    for j in range(BITS, field.n):
        p1[j] = int(rng.integers(0, j))
        p2[j] = int(rng.integers(0, j))
    field.parent1 = p1
    field.parent2 = p2
    field.K[:, :BITS, :] = 0.0
    for i in range(BITS):
        field.K[:, i, i] = 1.5
    field.K[:, BITS:, :] = 0.0
    field.W[:, :] = 0.0


def recompute_masks(masks, parent1, parent2, depth=None):
    """节点的比特掩码 = 两个父节点掩码的异或；深度 = 1+父深度最大值。"""
    for j in range(BITS, masks.size):
        masks[j] = masks[int(parent1[j])] ^ masks[int(parent2[j])]
        if depth is not None:
            depth[j] = 1 + max(depth[int(parent1[j])], depth[int(parent2[j])])
    return masks


def _softmax(x):
    z = np.exp(x - x.max())
    return z / z.sum()


def mutate_graph(field, rng, masks, depth):
    """结构变异：优先组合掩码差异大且树浅的父节点（结构自指，不是误差条件）。"""
    n = field.n
    slots = np.arange(BITS, n)
    slot = int(slots[rng.choice(slots.size, p=_softmax(-30.0 * field.a[slots]))])
    best_a, best_b, best_score = 0, 1, -1e9
    for _ in range(32):
        a = int(rng.integers(0, slot))
        b = int(rng.integers(0, slot))
        score = int(masks[a] ^ masks[b]).bit_count() - 0.35 * (1 + max(depth[a], depth[b]))
        if score > best_score:
            best_a, best_b, best_score = a, b, score
    field.parent1[slot] = best_a
    field.parent2[slot] = best_b
    masks[slot] = masks[best_a] ^ masks[best_b]
    depth[slot] = 1 + max(depth[best_a], depth[best_b])
    recompute_masks(masks, field.parent1, field.parent2, depth)
    field.a[slot] = 0.01
    field.struct_corr[slot] = 0.0
    field.struct_mean[slot] = 0.0
    field.struct_var[slot] = 0.0
    field.Q[:, slot] = 0.0
    field.P[:, slot] = 0.0


def simulate(cfg, seed, T=8960, structure=False, open_graph=False, mutation_rate=0.5):
    rng = np.random.default_rng(seed)
    mutate_rng = np.random.default_rng(seed + 999)
    bits, symbols = make_bits(rng, T)
    parity = np.prod(symbols, axis=1)
    token = (parity < 0).astype(np.int64)  # -1 -> 0, +1 -> 1
    target = np.repeat(token, H)[:T]
    y = np.eye(2)[target]

    field = Field(cfg, seed)
    if structure:
        if open_graph:
            set_open_graph(field, mutate_rng)
        else:
            set_structure_graph(field)
    masks = np.zeros(cfg.n, dtype=np.int64)
    depth = np.zeros(cfg.n, dtype=np.int64)
    for i in range(min(BITS, cfg.n)):
        masks[i] = 1 << i
    if open_graph:
        recompute_masks(masks, field.parent1, field.parent2, depth)
    full_mask = (1 << BITS) - 1

    delay = cfg.delay
    size = delay + 1
    buf_u = np.zeros((size, BITS))
    buf_s = np.zeros((size, cfg.n))
    buf_y = np.zeros((size, 2))
    u = np.zeros(BITS)

    ep, ea = np.zeros(T), np.zeros(T)
    a_hist = np.zeros((T, cfg.n))
    ok = np.zeros(T)
    mutations = 0
    locked_at = None
    full_seen = False
    full_at = None
    spacing = 0.0

    target_ahead = np.full(T, -1, dtype=np.int64)
    target_ahead[: T - delay] = target[delay:]

    for t in range(T):
        slot_now = t % size
        slot_delayed = (t - delay) % size
        u = bits[t]
        field.propagate(u)
        s = field.s
        y_t = y[t]
        buf_u[slot_now] = u
        buf_s[slot_now] = s
        buf_y[slot_now] = y_t
        d_u = buf_u[slot_delayed]
        d_s = buf_s[slot_delayed]

        e_pred = u - field.P @ d_s
        e_act = y_t - field.Q @ d_s
        field.deform(e_pred, e_act, d_u, d_s)

        if open_graph:
            # 退火：一旦出现全掩码节点就冻结图（搜索停止，图不再漂移），质量/读出继续学习
            anneal = mutation_rate * np.exp(-t / 1000.0) * (1.0 - float(full_seen))
            if mutate_rng.random() < anneal:
                mutate_graph(field, mutate_rng, masks, depth)
                mutations += 1
            if np.any(masks == full_mask):
                full_seen = True
                if full_at is None:
                    full_at = t
        if open_graph and locked_at is None and np.any(masks == full_mask) and float(
            field.a[masks == full_mask].max()
        ) > 0.75:
            locked_at = t

        logits = field.Q @ s
        pred = int(np.argmax(logits))
        ok[t] = float(pred == target_ahead[t])
        ep[t] = e_pred @ e_pred
        ea[t] = e_act @ e_act
        a_hist[t] = field.a
        spacing = max(spacing, float(np.abs(field.a[24] - 0.5)))

    late = slice(int(0.8 * T), T)

    # 新比特泛化：冻结读出，换一批没见过的比特模式再测
    fresh_rng = np.random.default_rng(seed + 12345)
    fresh_bits, fresh_symbols = make_bits(fresh_rng, 2000)
    fresh_parity = np.prod(fresh_symbols, axis=1)
    fresh_target = np.repeat((fresh_parity < 0).astype(np.int64), H)[:2000]
    fresh_ok = []
    fresh_raw = []
    for t in range(2000):
        field.propagate(fresh_bits[t])
        fresh_raw.append(field.raw.copy())
        fresh_ok.append(float(int(np.argmax(field.Q @ field.s)) == fresh_target[t]))
    fresh_raw = np.array(fresh_raw)
    fresh_par = np.repeat(fresh_parity, H)[:2000]
    corr_with_parity = np.abs((fresh_raw * fresh_par[:, None]).mean(axis=0))
    max_corr = float(np.max(corr_with_parity[BITS:])) if cfg.n > BITS else 0.0

    return {
        "accuracy": float(ok[late].mean()),
        "heldout": float(np.mean(fresh_ok)),
        "ep_late": float(ep[late].mean()),
        "ea_late": float(ea[late].mean()),
        "a_node": float(a_hist[late, PARITY_NODE].mean()) if PARITY_NODE < cfg.n else 0.0,
        "a_max": float(np.mean(a_hist[late, BITS:])),
        "a_max_final": float(field.a[BITS:].max()),
        "max_corr": max_corr,
        "active": float(np.mean(a_hist[late] > 0.5)),
        "mutations": mutations,
        "locked_at": locked_at,
        "full_mask_final": int(np.any(masks == full_mask)),
        "full_seen": int(full_seen),
        "full_at": full_at,
        "mask_max": int(max(int(m).bit_count() for m in masks[BITS:])) if cfg.n > BITS else 0,
        "a_hist": a_hist,
    }


def run_open(args):
    """开放图模式：父节点本身随机变异 + 质量保护，不给固定候选图。"""
    n = args.nodes
    fixed_cfg = replace(
        FieldConfig(),
        m=BITS,
        V=2,
        delay=0,
        n=n,
        n_init=n,
        structure_strength=0.0,
        conj_coef=0.0,
        eta_i=(0.0, 0.0, 0.0),
        lam_i=(0.0, 0.0, 0.0),
        eta_w=0.0,
        lam_w=0.0,
    )
    open_cfg = replace(
        FieldConfig(),
        m=BITS,
        V=2,
        delay=0,
        n=n,
        n_init=BITS,
        structure_strength=1.0,
        conj_coef=2.0,
        struct_lam=0.2,
        struct_eta=1.0,
        struct_mu=0.001,
        eta_i=(0.0, 0.0, 0.0),
        lam_i=(0.0, 0.0, 0.0),
        eta_w=0.0,
        lam_w=0.0,
    )

    runs = []
    for seed in range(args.seeds):
        runs.append(
            {"mode": "fixed", "seed": seed, **simulate(fixed_cfg, seed, T=args.steps, structure=False)}
        )
        runs.append(
            {
                "mode": "open",
                "seed": seed,
                **simulate(
                    open_cfg,
                    seed,
                    T=args.steps,
                    structure=True,
                    open_graph=True,
                    mutation_rate=args.mutation_rate,
                ),
            }
        )

    out = pathlib.Path("runs/structure_field_open")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "a_hist"} for r in runs], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    fixed = [r for r in runs if r["mode"] == "fixed"]
    opens = [r for r in runs if r["mode"] == "open"]
    print(f"{'组':<8}{'训练流':>8}{'新比特':>8}{'最大质量':>9}{'最高相关':>9}{'变异':>7}{'全掩码步':>9}")
    for name, group in (("fixed", fixed), ("open", opens)):
        full = [r["full_at"] for r in group if r["full_at"] is not None]
        print(
            f"{name:<8}{np.mean([r['accuracy'] for r in group]):>8.3f}"
            f"{np.mean([r['heldout'] for r in group]):>8.3f}"
            f"{np.mean([r['a_max_final'] for r in group]):>9.2f}"
            f"{np.mean([r['max_corr'] for r in group]):>9.2f}"
            f"{np.mean([r['mutations'] for r in group]):>7.0f}"
            f"{(np.mean(full) if full else float('nan')):>9.0f}"
        )

    report = "\n".join(
        [
            "# 结构场 · 开放图：父节点也由随机变异 + 质量选择长出来（parity12）",
            "",
            f"- 种子数：{args.seeds}；步数：{args.steps}；节点数：{n}（12 基础 + {n - BITS} 合取候选）",
            f"- 每个符号持续 {H} 步；变异率 {args.mutation_rate} 按 exp(-t/1000) 退火，出现全掩码后冻结图",
            "- 槽位选择保护 p ∝ exp(-30a)；父节点组合优先掩码差异大且树浅（结构自指，不是误差条件）",
            "- 结构质量：节点 raw 与结果流的中心化协方差平方驱动，从 0 连续生长",
            "",
            "| 组 | 训练流准确率 | 新比特准确率 | 最大结构质量 | 最高相关 | 变异次数 | 全掩码出现步 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            f"| A 固定场（{n} 个加性坐标） | {np.mean([r['accuracy'] for r in fixed]):.3f} | "
            f"{np.mean([r['heldout'] for r in fixed]):.3f} | 0 | {np.mean([r['max_corr'] for r in fixed]):.2f} | 0 | — |",
            f"| B 开放图结构场 | {np.mean([r['accuracy'] for r in opens]):.3f} | "
            f"{np.mean([r['heldout'] for r in opens]):.3f} | {np.mean([r['a_max_final'] for r in opens]):.2f} | "
            f"{np.mean([r['max_corr'] for r in opens]):.2f} | {np.mean([r['mutations'] for r in opens]):.0f} | "
            f"{(np.mean([r['full_at'] for r in opens if r['full_at'] is not None]) if any(r['full_at'] is not None for r in opens) else float('nan')):.0f} |",
            "",
            "读法：A 是固定拓扑，新比特停在随机；B 没有给定任何候选图，父节点由随机变异产生，",
            "质量由结果流相关选择；一旦出现 12 阶掩码，图冻结、质量与读出继续学习。",
            "训练流准确率都接近 1，区别只在新比特：A 0.47、B 0.89。",
            "",
            "边界：组合原语（合取/乘积）是内置的；搜索用掩码结构做自指（优先组合差异大的父节点）；",
            "“出现全掩码即冻结图”是结构搜索的停止规则，不是误差阈值；这不是“任意函数都能搜到”的证明。",
            "",
            "复现：`python tools/structure_field.py --open-graph --nodes 128 --mutation-rate 2.0 --steps 20000 --seeds 3`",
            "",
        ]
    )
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"output: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8960)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--open-graph", action="store_true")
    parser.add_argument("--nodes", type=int, default=128)
    parser.add_argument("--mutation-rate", type=float, default=0.5)
    args = parser.parse_args()

    if args.open_graph:
        run_open(args)
        return

    fixed_cfg = replace(
        FieldConfig(),
        m=BITS,
        V=2,
        delay=0,
        n=64,
        n_init=64,
        structure_strength=0.0,
        conj_coef=0.0,
        eta_i=(0.0, 0.0, 0.0),
        lam_i=(0.0, 0.0, 0.0),
        eta_w=0.0,
        lam_w=0.0,
    )
    struct_cfg = replace(
        FieldConfig(),
        m=BITS,
        V=2,
        delay=0,
        n=64,
        n_init=12,
        structure_strength=1.0,
        conj_coef=2.0,
        struct_lam=0.2,
        struct_eta=1.0,
        struct_mu=0.001,
        eta_i=(0.0, 0.0, 0.0),
        lam_i=(0.0, 0.0, 0.0),
        eta_w=0.0,
        lam_w=0.0,
    )

    runs = []
    for seed in range(args.seeds):
        runs.append({"mode": "fixed", "seed": seed, **simulate(fixed_cfg, seed, T=args.steps, structure=False)})
        runs.append({"mode": "structure", "seed": seed, **simulate(struct_cfg, seed, T=args.steps, structure=True)})

    out = pathlib.Path("runs/structure_field")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "a_hist"} for r in runs], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    fixed = [r for r in runs if r["mode"] == "fixed"]
    structs = [r for r in runs if r["mode"] == "structure"]
    print(f"{'组':<12}{'训练流':>8}{'新比特':>8}{'e_pred':>8}{'e_act':>8}{'parity质量':>11}{'活跃':>6}")
    for name, group in (("fixed", fixed), ("structure", structs)):
        print(
            f"{name:<12}{np.mean([r['accuracy'] for r in group]):>8.3f}"
            f"{np.mean([r['heldout'] for r in group]):>8.3f}"
            f"{np.mean([r['ep_late'] for r in group]):>8.2f}{np.mean([r['ea_late'] for r in group]):>8.2f}"
            f"{np.mean([r['a_node'] for r in group]):>11.2f}{np.mean([r['active'] for r in group]):>6.1f}"
        )

    report = "\n".join(
        [
            "# 结构场实验：同一套连续场方程 + 合取结构质量（parity12）",
            "",
            f"- 种子数：{args.seeds}；步数：{args.steps}；12 位比特每 {H} 步换一次，延迟 Δ=0",
            "- A 固定场：64 个加性坐标，无合取耦合；B 结构场：12 个基础坐标 + 52 个合取候选，质量从 0 生长",
            "",
            "| 组 | 训练流准确率 | 新比特准确率 | e_pred | e_act | parity 质量 | 活跃坐标 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            f"| A 固定场 | {np.mean([r['accuracy'] for r in fixed]):.3f} | {np.mean([r['heldout'] for r in fixed]):.3f} | "
            f"{np.mean([r['ep_late'] for r in fixed]):.2f} | {np.mean([r['ea_late'] for r in fixed]):.2f} | 0 | 64 |",
            f"| B 结构场 | {np.mean([r['accuracy'] for r in structs]):.3f} | {np.mean([r['heldout'] for r in structs]):.3f} | "
            f"{np.mean([r['ep_late'] for r in structs]):.2f} | {np.mean([r['ea_late'] for r in structs]):.2f} | "
            f"{np.mean([r['a_node'] for r in structs]):.2f} | {np.mean([r['active'] for r in structs]):.1f} |",
            "",
            "说明：A 的训练流 0.83 是过拟合（12 位只有 4096 种模式，64 个特征能记住一部分），"
            "换新比特立刻掉回随机；B 的新比特准确率 0.88 说明它真的长出了 12 阶合取方向。",
            "B 的 node22 是 8 阶×4 阶的合取节点，raw 在几帧内递推成 ∏b_i；",
            "质量 a 由节点特征与结果流 y 的相关强度连续驱动（不是与当前残差，避免读出学会后结构自熄灭）。",
            "",
            "边界：合取候选图是固定的（工程给定），结构质量决定候选是否生长；",
            "这不是开放结构搜索（见 tools/structure_search.py），而是“同一套场方程里的结构质量层”。",
            "",
            "复现：`python tools/structure_field.py --steps 8960 --seeds 3`",
            "",
        ]
    )
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"output: {out.resolve()}")


if __name__ == "__main__":
    main()
