"""读数：连续失配轨迹的滑动平均、分任务窗口统计、判据。

这里只做读数，不参与场的学习；没有任何 if。

窗口定义（重要）：
    驱动峰值 peak   = 2%–8%   输入流已经建立、但场尚未适应的失配峰值
    早期基线 early  = 5%–15%  更保守的"已经驱动但还没学好"基线
    早期形成 formed = 25%–40% 早期形成的传导结构（探针回退判据用）
    后期 late       = 85%–100%
    切换前 pre      = 40%–48%；切换后 post = 50%–58%；结束段 end = 90%–100%

命中率注意事项：
    emit_ok[t] 比较的是 t 时刻的采样与 t+Δ 时刻的结果，因此评分掩码必须同时满足
    t 与 t+Δ 属于同一任务（跨段边界的预测不可知，不计入分任务命中率）。
"""

import numpy as np

TASK_NAMES = ("dialogue", "tool", "correction")
TASK_CHANCE = (1.0 / 9.0, 1.0 / 3.0, 1.0 / 2.0)
TASK_BEST_CONST = (1.0 / 8.0, 0.5, 1.0)
CURVE_POINTS = 120


def exponential_average(values, tau):
    """固定时间常数的指数滑动平均（连续读数，不是阈值判断）。"""
    rate = 1.0 - np.exp(-1.0 / tau)
    out = np.empty_like(values)
    acc = float(values[0])
    for i in range(values.size):
        acc = acc + rate * (float(values[i]) - acc)
        out[i] = acc
    return out


def window_mean(values, mask, start, stop):
    """窗口均值。空掩码返回 nan，不再静默返回 0。"""
    weights = mask[start:stop]
    with np.errstate(invalid="ignore", divide="ignore"):
        return float((values[start:stop] * weights).sum() / weights.sum())


def _downsample(values, points=CURVE_POINTS):
    idx = np.linspace(0, values.size - 1, points).astype(np.int64)
    return values[idx]


def _spectrum(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    energy = float(singular @ singular)
    effective_rank = float(singular.sum() ** 2 / np.maximum(energy, 1e-30))
    condition = float(singular[0] / np.maximum(singular[-1], 1e-12))
    return effective_rank, condition


def summarize(trace, cfg):
    T = trace.T
    V = cfg.V
    peak = (int(0.02 * T), int(0.08 * T))
    early = (int(0.05 * T), int(0.15 * T))
    formed = (int(0.25 * T), int(0.40 * T))
    late = (int(0.85 * T), T)
    pre_shift = (int(0.40 * T), int(0.48 * T))
    post_shift = (int(0.50 * T), int(0.58 * T))
    end = (int(0.90 * T), T)

    y_bar = trace.y_hist.mean(axis=0)
    base_a_const = ((trace.y_hist - y_bar) ** 2).sum(axis=1)
    one = np.ones(T)
    emit_valid = one.copy()
    emit_valid[T - cfg.delay:] = 0.0
    aligned = emit_valid * (trace.task == trace.task_ahead).astype(np.float64)
    pair_answer_ahead = np.zeros(T)
    pair_answer_ahead[: T - cfg.delay] = trace.pair_answer[cfg.delay:]
    pair_ahead2 = aligned * (trace.pair_ahead == 2).astype(np.float64) * pair_answer_ahead
    probe_target = aligned * trace.probe_ahead.astype(np.float64)
    chance_tick = np.select(
        [trace.task_ahead == 0, trace.task_ahead == 1],
        [TASK_CHANCE[0], TASK_CHANCE[1]],
        default=TASK_CHANCE[2],
    )
    probe = trace.probe.astype(np.float64)
    # 被改动的"回答"：只统计 2 号对里作为回答的 tick（prompt 4 没有变，不计入）
    changed = (trace.pair == 2).astype(np.float64) * trace.pair_answer.astype(np.float64)
    tasks = [(trace.task == k).astype(np.float64) for k in range(len(TASK_NAMES))]
    # 每条流自己的常数预测基线（用该流结果的均值），不是全局均值
    task_const = [
        ((trace.y_hist - trace.y_hist[trace.task == k].mean(axis=0)) ** 2).sum(axis=1)
        for k in range(len(TASK_NAMES))
    ]

    ep_peak = window_mean(trace.ep_sq, one, *peak)
    ep_early = window_mean(trace.ep_sq, one, *early)
    ep_late = window_mean(trace.ep_sq, one, *late)
    ea_peak = window_mean(trace.ea_sq, one, *peak)
    ea_early = window_mean(trace.ea_sq, one, *early)
    ea_late = window_mean(trace.ea_sq, one, *late)
    bp_late = window_mean(trace.base_p, one, *late)
    bc_late = window_mean(base_a_const, one, *late)

    probe_ep_formed = window_mean(trace.ep_sq, probe, *formed)
    probe_ep_late = window_mean(trace.ep_sq, probe, *late)
    probe_ea_formed = window_mean(trace.ea_sq, probe, *formed)
    probe_ea_late = window_mean(trace.ea_sq, probe, *late)
    probe_acc_formed = window_mean(trace.emit_ok, probe * probe_target, *formed)
    probe_acc_late = window_mean(trace.emit_ok, probe * probe_target, *late)

    pair_ea_pre = window_mean(trace.ea_sq, changed, *pre_shift)
    pair_ea_post = window_mean(trace.ea_sq, changed, *post_shift)
    pair_ea_end = window_mean(trace.ea_sq, changed, *end)
    pair_acc_pre = window_mean(trace.emit_ok, pair_ahead2, *pre_shift)
    pair_acc_post = window_mean(trace.emit_ok, pair_ahead2, *post_shift)
    pair_acc_end = window_mean(trace.emit_ok, pair_ahead2, *end)

    k_formed = np.array([window_mean(trace.k_norm[:, i], one, *formed) for i in range(cfg.L)])
    k_late = np.array([window_mean(trace.k_norm[:, i], one, *late) for i in range(cfg.L)])
    k_max = float(np.nanmax(trace.k_norm))
    k_active_late = window_mean(trace.k_active, one, *late)
    w_late = window_mean(trace.w_norm, one, *late)
    p_late = window_mean(trace.p_norm, one, *late)
    q_late = window_mean(trace.q_norm, one, *late)
    s_late = window_mean(trace.s_norm, one, *late)
    finite = bool(
        np.logical_and(
            np.isfinite(trace.ep_sq).all(),
            np.logical_and(
                np.isfinite(trace.ea_sq).all(),
                np.logical_and(
                    np.isfinite(trace.k_norm).all(),
                    np.logical_and(
                        np.isfinite(trace.w_norm).all(),
                        np.logical_and(np.isfinite(trace.p_norm).all(), np.isfinite(trace.q_norm).all()),
                    ),
                ),
            ),
        )
    )

    acc_early = window_mean(trace.emit_ok, aligned, *early)
    acc_late = window_mean(trace.emit_ok, aligned, *late)
    chance_late = window_mean(chance_tick, aligned, *late)
    coverage = window_mean(aligned, one, *late)

    # 符号切换点：目标在 t 与 t-1 之间发生变化。只有带记忆的场才可能提前猜中。
    previous_target = np.concatenate([np.full(1, -1, dtype=np.int64), trace.target_ahead[:-1]])
    switch = aligned * (trace.target_ahead != previous_target).astype(np.float64)
    switch_early = window_mean(trace.emit_ok, switch, *early)
    switch_late = window_mean(trace.emit_ok, switch, *late)
    switch_coverage = window_mean(switch, one, *late)
    k_ratio = k_late / np.maximum(k_formed, 1e-9)

    eff_rank = np.zeros(cfg.L)
    condition = np.zeros(cfg.L)
    for i in range(cfg.L):
        eff_rank[i], condition[i] = _spectrum(trace.k_final[i])

    # 对话/工具两条流：后期要低于各自的平凡预测器；纠正段任务在相位内恒定
    # （常数输出即 100%），不纳入"学到"判据，只在切换适应表里单独报告。
    learned_tasks = (0, 1)
    task_ep_ok = np.array(
        [
            window_mean(trace.ep_sq, tasks[k], *late) < 0.75 * window_mean(trace.base_p, tasks[k], *late)
            for k in learned_tasks
        ]
    )
    task_ea_ok = np.array(
        [
            window_mean(trace.ea_sq, tasks[k], *late) < 0.90 * window_mean(task_const[k], tasks[k], *late)
            for k in learned_tasks
        ]
    )
    task_acc_ok = np.array(
        [
            window_mean(trace.emit_ok, tasks[k] * aligned, *late) > TASK_BEST_CONST[k]
            for k in learned_tasks
        ]
    )
    task_decline = np.logical_and(np.logical_and(task_ep_ok, task_ea_ok), task_acc_ok)
    flags = {
        "pred_decline": bool(ep_late < 0.90 * ep_early),
        "pred_beats_persistence": bool(ep_late < 0.50 * bp_late),
        "act_decline": bool(ea_late < 0.90 * ea_early),
        "act_beats_constant": bool(ea_late < 0.75 * bc_late),
        "all_tasks_decline": bool(task_decline.all()),
        "probe_no_regression": bool(
            np.logical_and(probe_ep_late <= 1.10 * probe_ep_formed, probe_ea_late <= 1.10 * probe_ea_formed)
        ),
        "conduction_stable": bool(
            np.logical_and(
                finite,
                np.logical_and(
                    k_max < 20.0,
                    np.logical_and(
                        np.logical_and(k_ratio.min() > 0.15, k_ratio.max() < 5.0),
                        np.logical_and(
                            np.logical_and(k_active_late > 0.5, k_late.min() > 0.05),
                            eff_rank.min() >= 2.0,
                        ),
                    ),
                ),
            )
        ),
        "adapts_after_shift": bool(
            np.logical_and(
                pair_ea_post > pair_ea_pre,
                np.logical_and(pair_ea_end < pair_ea_post, pair_acc_end > pair_acc_post),
            )
        ),
        "emission_learns": bool(np.logical_and(acc_late > 2.0 * chance_late, acc_late > acc_early + 0.10)),
    }

    curves = {
        "ep": _downsample(exponential_average(trace.ep_sq, 200.0)).tolist(),
        "ea": _downsample(exponential_average(trace.ea_sq, 200.0)).tolist(),
        "acc": _downsample(exponential_average(trace.emit_ok * aligned, 200.0)).tolist(),
        "base_p": _downsample(exponential_average(trace.base_p, 200.0)).tolist(),
        "base_a": _downsample(exponential_average(base_a_const, 200.0)).tolist(),
        "k0": _downsample(exponential_average(trace.k_norm[:, 0], 200.0)).tolist(),
        "k1": _downsample(exponential_average(trace.k_norm[:, 1], 200.0)).tolist(),
        "k2": _downsample(exponential_average(trace.k_norm[:, 2], 200.0)).tolist(),
    }

    values = {
        "T": T,
        "t_shift": float(trace.t_shift),
        "ep_peak": ep_peak,
        "ep_early": ep_early,
        "ep_late": ep_late,
        "ep_drop_peak": ep_late / np.maximum(ep_peak, 1e-12),
        "ep_drop_early": ep_late / np.maximum(ep_early, 1e-12),
        "ea_peak": ea_peak,
        "ea_early": ea_early,
        "ea_late": ea_late,
        "ea_drop_peak": ea_late / np.maximum(ea_peak, 1e-12),
        "ea_drop_early": ea_late / np.maximum(ea_early, 1e-12),
        "persistence_late": bp_late,
        "const_act_late": bc_late,
        "ep_vs_persistence": ep_late / np.maximum(bp_late, 1e-12),
        "ea_vs_constant": ea_late / np.maximum(bc_late, 1e-12),
        "probe_ep_formed": probe_ep_formed,
        "probe_ep_late": probe_ep_late,
        "probe_ea_formed": probe_ea_formed,
        "probe_ea_late": probe_ea_late,
        "probe_acc_formed": probe_acc_formed,
        "probe_acc_late": probe_acc_late,
        "pair2_ea_pre": pair_ea_pre,
        "pair2_ea_post": pair_ea_post,
        "pair2_ea_end": pair_ea_end,
        "pair2_acc_pre": pair_acc_pre,
        "pair2_acc_post": pair_acc_post,
        "pair2_acc_end": pair_acc_end,
        "emit_acc_early": acc_early,
        "emit_acc_late": acc_late,
        "emit_acc_switch_early": switch_early,
        "emit_acc_switch_late": switch_late,
        "switch_coverage_late": switch_coverage,
        "chance_late": chance_late,
        "emit_coverage_late": coverage,
        "chance": float(np.mean(TASK_CHANCE)),
        "w_norm_late": w_late,
        "p_norm_late": p_late,
        "q_norm_late": q_late,
        "s_norm_late": s_late,
        "k_active_late": k_active_late,
        "k_max": k_max,
        "finite": float(finite),
    }
    for i in range(cfg.L):
        values[f"k_norm_formed_{i}"] = float(k_formed[i])
        values[f"k_norm_late_{i}"] = float(k_late[i])
        values[f"k_norm_ratio_{i}"] = float(k_ratio[i])
        values[f"k_effective_rank_{i}"] = float(eff_rank[i])
        values[f"k_condition_{i}"] = float(condition[i])
    for i, name in enumerate(TASK_NAMES):
        mask = tasks[i]
        values[f"{name}_ep_early"] = window_mean(trace.ep_sq, mask, *early)
        values[f"{name}_ep_late"] = window_mean(trace.ep_sq, mask, *late)
        values[f"{name}_ea_early"] = window_mean(trace.ea_sq, mask, *early)
        values[f"{name}_ea_late"] = window_mean(trace.ea_sq, mask, *late)
        values[f"{name}_ep_vs_persistence"] = window_mean(trace.ep_sq, mask, *late) / np.maximum(
            window_mean(trace.base_p, mask, *late), 1e-12
        )
        values[f"{name}_ea_vs_constant"] = window_mean(trace.ea_sq, mask, *late) / np.maximum(
            window_mean(task_const[i], mask, *late), 1e-12
        )
        values[f"{name}_acc_early"] = window_mean(trace.emit_ok, mask * aligned, *early)
        values[f"{name}_acc_late"] = window_mean(trace.emit_ok, mask * aligned, *late)
        values[f"{name}_amax_late"] = window_mean(trace.argmax_ok, mask * aligned, *late)
        values[f"{name}_chance"] = float(TASK_CHANCE[i])

    return {"values": values, "flags": flags, "curves": curves}


def aggregate(runs):
    first = runs[0]
    agg = {"n_runs": len(runs), "values": {}, "flags": {}, "curves": {}}
    for key in first["values"]:
        data = np.array([float(run["values"][key]) for run in runs])
        agg["values"][key] = {"mean": float(data.mean()), "std": float(data.std())}
    for key in first["flags"]:
        agg["flags"][key] = int(np.sum([bool(run["flags"][key]) for run in runs]))
    for key in first["curves"]:
        agg["curves"][key] = np.mean(np.array([run["curves"][key] for run in runs]), axis=0).tolist()
    return agg
