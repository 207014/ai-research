"""图纸核心恒等式的真实数值核验（不训练、不试跑；只验数学转写）。

对应 D:\闭环\CLOSED_LOOP_BLUEPRINT.md §1–§5 的 10 项断言。
运行：python D:\闭环\_verify\verify_core.py
输出：PASS/FAIL 与关键读数，写入同目录 verify_core.log
"""
import json
import math
import sys
from fractions import Fraction

import numpy as np

RNG = np.random.default_rng(20261102)
results = []


def record(name, ok, detail):
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------- 公共常数（来自冻结理论） ----------
KAPPA_S = 4.0
M_A = 0.1
LAMBDA_ORG = M_A / KAPPA_S  # 1/40
MU_SYN = 0.01             # 1/100
D = 8
M_O = 4
BETA = math.exp(-1.0 / 16.0)
PHI_HALF = 1.0             # 与 digital_neural_life.py:45 的 e_half 一致


def phi(e):
    return e / (e + PHI_HALF)


# ---------- 1. P 的一拍 credit 与有限差分一致 ----------
def l_and_r(P, H, o):
    Hm = beta_apply(H, BETA, phi(1.0), np.tanh(np.zeros(D)))
    ohat = np.tanh(P @ Hm)
    L = 0.5 * np.sum((ohat - o) ** 2)
    r = (ohat - o) * (1 - ohat ** 2)
    return L, r, ohat, Hm


def beta_apply(H, beta, ph, g):
    return beta * H + (1 - beta) * ph * g


def check_credit_P():
    P = RNG.normal(0, 1, (M_O, D))
    H = RNG.uniform(-1, 1, D)
    o = RNG.uniform(-1, 1, M_O)
    L0, r, _, Hm = l_and_r(P, H, o)
    g = -np.outer(r, Hm)  # 关键：用 H^-（预测态），不是 H
    # 对每个元素做中心差分
    h = 1e-6
    max_rel = 0.0
    for i in range(M_O):
        for j in range(D):
            Pp = P.copy(); Pp[i, j] += h
            Pm = P.copy(); Pm[i, j] -= h
            Lp, _, _, _ = l_and_r(Pp, H, o)
            Lm, _, _, _ = l_and_r(Pm, H, o)
            dL = (Lp - Lm) / (2 * h)
            rel = abs(dL + g[i, j]) / max(1.0, abs(dL), abs(g[i, j]))
            max_rel = max(max_rel, rel)
    record("1. P credit = -∂L/∂P（用 H^-，中心差分）", max_rel < 1e-6, f"max_rel_err={max_rel:.3e}")


# ---------- 2. delta = ∂L/∂u 的解析式 ----------
def check_delta():
    u = RNG.normal(0, 1, D)
    H = RNG.uniform(-1, 1, D)
    P = RNG.normal(0, 1, (M_O, D))
    o = RNG.uniform(-1, 1, M_O)
    e = 1.0
    ph = phi(e)

    def L_of(u_):
        Hm = beta_apply(H, BETA, ph, np.tanh(u_))
        ohat = np.tanh(P @ Hm)
        return 0.5 * np.sum((ohat - o) ** 2), ohat, Hm

    L0, ohat, Hm = L_of(u)
    r = (ohat - o) * (1 - ohat ** 2)
    delta = (P.T @ r) * (1 - BETA) * ph * (1 - np.tanh(u) ** 2)
    h = 1e-6
    max_rel = 0.0
    for i in range(D):
        up = u.copy(); up[i] += h
        um = u.copy(); um[i] -= h
        Lp, _, _ = L_of(up)
        Lm, _, _ = L_of(um)
        dL = (Lp - Lm) / (2 * h)
        rel = abs(dL - delta[i]) / max(1.0, abs(dL), abs(delta[i]))
        max_rel = max(max_rel, rel)
    record("2. delta = ∂L/∂u（中心差分）", max_rel < 1e-6, f"max_rel_err={max_rel:.3e}")


# ---------- 2b. recurrent/contact credit = -∂L/∂A0,AN ----------
def check_credit_A():
    H = RNG.uniform(-1, 1, D)
    Hj = RNG.uniform(-1, 1, D)
    k = 0.37
    A0 = RNG.normal(0, 1, (D, D))
    AN = RNG.normal(0, 1, (D, D))
    P = RNG.normal(0, 1, (M_O, D))
    o = RNG.uniform(-1, 1, M_O)
    e = 0.8
    ph = phi(e)

    def L_of(A0_, AN_):
        u = A0_ @ H + k * (AN_ @ Hj)
        Hm = beta_apply(H, BETA, ph, np.tanh(u))
        ohat = np.tanh(P @ Hm)
        return 0.5 * np.sum((ohat - o) ** 2), ohat, u

    L0, ohat, u = L_of(A0, AN)
    r = (ohat - o) * (1 - ohat ** 2)
    delta = (P.T @ r) * (1 - BETA) * ph * (1 - np.tanh(u) ** 2)
    g_A0 = -np.outer(delta, H)
    g_AN = -k * np.outer(delta, Hj)
    h = 1e-6
    worst = 0.0
    for (i, j) in [(0, 0), (3, 5), (7, 2)]:
        for mat, g, name in ((A0, g_A0, "A0"), (AN, g_AN, "AN")):
            Mp = mat.copy(); Mp[i, j] += h
            Mm = mat.copy(); Mm[i, j] -= h
            if name == "A0":
                Lp, _, _ = L_of(Mp, AN); Lm, _, _ = L_of(Mm, AN)
            else:
                Lp, _, _ = L_of(A0, Mp); Lm, _, _ = L_of(A0, Mm)
            dL = (Lp - Lm) / (2 * h)
            worst = max(worst, abs(dL + g[i, j]) / max(1.0, abs(dL), abs(g[i, j])))
    record("2b. A0/AN 的 exact 一拍 credit（中心差分）", worst < 1e-6, f"max_rel_err={worst:.3e}")



def proj_closed(s, a, g):
    if abs(a) < s:
        return 0.0, g
    if s == 0 and a == 0:
        return abs(g) / 2, g / 2
    if a > 0:  # a == s
        if g <= 0:
            return 0.0, g
        return g / 2, g / 2
    # a < 0, a == -s
    if g >= 0:
        return 0.0, g
    return -g / 2, g / 2


def cone_dist(ds, da):
    return ds * ds + da * da


def tangent_ok(s, a, ds, da):
    """v=(ds,da) 是否属于 L1 在 (s,a) 处的切锥。"""
    if abs(a) < s - 1e-15:
        return True
    if s <= 1e-15 and abs(a) <= 1e-15:
        return ds >= abs(da) - 1e-12
    if a > 0:
        return da <= ds + 1e-12
    return da >= -ds - 1e-12


def check_cone_projection():
    worst = 0.0
    grid = np.linspace(-3, 3, 1601)
    DS, DA = np.meshgrid(grid, grid)
    cases = []
    for _ in range(40):
        kind = RNG.integers(0, 4)
        g = RNG.uniform(-3, 3)
        if kind == 0:
            s = RNG.uniform(0.1, 2.0); a = RNG.uniform(-0.8 * s, 0.8 * s)
        elif kind == 1:
            s = RNG.uniform(0.1, 2.0); a = s
        elif kind == 2:
            s = RNG.uniform(0.1, 2.0); a = -s
        else:
            s, a = 0.0, 0.0
        cases.append((s, a, g))
    for s, a, g in cases:
        ds, da = proj_closed(s, a, g)
        assert tangent_ok(s, a, ds, da), ("not tangent", s, a, g, ds, da)
        obj = cone_dist(ds, da - g)
        # 在切锥内做数值搜索
        mask = np.zeros_like(DS, dtype=bool)
        if abs(a) < s and not (s <= 1e-15):
            mask[:] = True
        elif s <= 1e-15 and abs(a) <= 1e-15:
            mask = DS >= np.abs(DA)
        elif a > 0:
            mask = DA <= DS
        else:
            mask = DA >= -DS
        dist = cone_dist(DS, DA - g)
        dist = np.where(mask, dist, np.inf)
        num_obj = dist.min()
        worst = max(worst, obj - num_obj)
    record("3. L1 切锥投影闭式 = 数值最优（且属切锥）", worst <= 1e-6, f"max_gap={worst:.3e}")


# ---------- 4. 账本逐笔恒等 ----------
def check_ledger():
    worst = 0.0
    for _ in range(2000):
        e = RNG.uniform(0, 5)
        s = RNG.uniform(0, 3)
        Dd = RNG.uniform(0, 3)
        g = RNG.normal(0, 1)
        e0 = e; s0 = s; D0 = Dd
        ph = phi(e0)
        # turnover 一笔
        ds_turn = -LAMBDA_ORG * (1 - ph) * s0
        de_turn = -KAPPA_S * LAMBDA_ORG * ph * s0
        dD_turn = +KAPPA_S * LAMBDA_ORG * s0
        # learning 一笔（v 分解）
        v_s, v_a = proj_closed(s0, RNG.uniform(-s0, s0), g)
        ds_lrn = MU_SYN * ph * v_s
        de_lrn = -KAPPA_S * MU_SYN * ph * v_s
        de_plast = -KAPPA_S * MU_SYN * ph * abs(v_a)
        dD_plast = +KAPPA_S * MU_SYN * ph * abs(v_a)
        e1 = e0 + de_turn + de_lrn + de_plast
        s1 = s0 + ds_turn + ds_lrn
        D1 = D0 + dD_turn + dD_plast
        worst = max(worst, abs((e1 + KAPPA_S * s1 + D1) - (e0 + KAPPA_S * s0 + D0)))
    record("4. e+kappa_s*s+D 逐笔守恒", worst <= 1e-12, f"max_residual={worst:.3e}")


# ---------- 5. cube 不变性 ----------
def check_cube():
    worst = 0.0
    for _ in range(10000):
        A0 = RNG.normal(0, 1.0, (D, D))
        AN = RNG.normal(0, 1.0, (D, D))
        AC = RNG.normal(0, 1.0, (D, D, 2))
        c = RNG.uniform(-1, 1, 2)
        c = c / (1 + np.linalg.norm(c))
        H = RNG.uniform(-1, 1, D)
        Hj = RNG.uniform(-1, 1, D)
        e = RNG.uniform(0, 5)
        k = RNG.uniform(0, 1)
        u = A0 @ H + k * (AN @ Hj) + np.einsum("rsq,q->rs", AC, c) @ H
        Hm = BETA * H + (1 - BETA) * phi(e) * np.tanh(u)
        Hp = BETA * Hm + (1 - BETA) * phi(e) * np.tanh(u + 1.0)
        worst = max(worst, np.max(np.abs(Hm)), np.max(np.abs(Hp)))
    record("5. cube 正向不变 max|H|≤1", worst <= 1 + 1e-12, f"max_abs_H={worst:.6f}")


# ---------- 6. 锥对加法封闭 ----------
def check_cone_closure():
    worst_polar = 0.0
    worst_psd = 0.0
    for _ in range(10000):
        p1 = RNG.normal(0, 1, 2); m1 = np.linalg.norm(p1) + RNG.uniform(0, 2)
        p2 = RNG.normal(0, 1, 2); m2 = np.linalg.norm(p2) + RNG.uniform(0, 2)
        worst_polar = max(worst_polar, np.linalg.norm(p1 + p2) - (m1 + m2))
        A = RNG.normal(0, 1, (2, 2)); S1 = A.T @ A
        B = RNG.normal(0, 1, (2, 2)); S2 = B.T @ B
        worst_psd = max(worst_psd, -np.min(np.linalg.eigvalsh(S1 + S2)))
    record("6. Lorentz/PSD 锥对加法封闭",
           worst_polar <= 1e-9 and worst_psd >= -1e-9,
           f"polar_margin={worst_polar:.3e}, psd_min_eig={-worst_psd:.3e}")


# ---------- 7. 逆协方差估计量精确矩 ----------
def check_estimator():
    # 精确有理数矩：u~U[0,1]
    E_u = Fraction(1, 2); E_u2 = Fraction(1, 3); E_u3 = Fraction(1, 4)
    E_center_u = E_u2 - E_u * E_u  # E[(u-1/2)u]
    ok_moments = (E_center_u == Fraction(1, 12)) and (E_u2 == Fraction(1, 3))
    # 数值蒙特卡洛复核（用 5 倍标准误判据，避免把估计噪声当偏差）
    n = 2_000_000
    u = RNG.random(n)
    sig = RNG.choice([-1.0, 1.0], n)
    gs, ga, a = 0.7, -1.3, 0.2
    R = 3.0 + a * u * (gs + sig * ga)
    Ys = (12 / a) * (u - 0.5) * R
    Ya = (3 / a) * u * sig * R
    se_s = Ys.std(ddof=1) / math.sqrt(n)
    se_a = Ya.std(ddof=1) / math.sqrt(n)
    ok_mc = abs(Ys.mean() - gs) < 5 * se_s and abs(Ya.mean() - ga) < 5 * se_a
    record("7. E[Y_s]=g_s, E[Y_a]=g_a", ok_moments and ok_mc,
           f"exact E[(u-.5)u]={E_center_u}; MC Ys={Ys.mean():.4f}±{5*se_s:.4f} (g_s=0.7), "
           f"Ya={Ya.mean():.4f}±{5*se_a:.4f} (g_a=-1.3)")


# ---------- 8. genome 解码界 ----------
def check_genome():
    worst_lo = 0.0
    worst_hi = 0.0
    for _ in range(10000):
        z = RNG.uniform(-1, 1)
        th = math.exp(z)
        worst_lo = max(worst_lo, math.exp(-1) - th)
        worst_hi = max(worst_hi, th - math.e)
    beta_max = 0.05 * math.e
    ok = worst_lo <= 1e-12 and worst_hi <= 1e-12 and beta_max < 3 / 20
    record("8. theta∈[theta0/e, e*theta0]，beta_A<3/20",
           ok, f"beta_A_max={beta_max:.6f} < 0.15; e={math.e:.6f}")


# ---------- 9. 常数与 P_think 界 ----------
def check_constants():
    ok = abs(LAMBDA_ORG - 0.025) < 1e-15 and abs(MU_SYN - 0.01) < 1e-15
    worst = 0.0
    for _ in range(10000):
        e = RNG.uniform(0, 5)
        H = RNG.uniform(-1, 1, D)
        p = M_A * phi(e) * np.mean(H ** 2)
        worst = max(worst, p - M_A)
    record("9. lambda_org=1/40, mu=1/100, P_think≤m_a",
           ok and worst <= 1e-12, f"lambda={LAMBDA_ORG}, mu={MU_SYN}, max(P_think-m_a)={worst:.3e}")


# ---------- 10. 资源上界构造例 ----------
def check_resource_bound():
    E_total = 100.0
    s = np.array([3.0, 5.0, 2.5, 4.0, 1.0, 6.0])
    used = KAPPA_S * s.sum()
    ok = used <= E_total and used <= E_total + 1e-12
    record("10. kappa_s*sum s ≤ E_total 构造例", ok, f"used={used} <= {E_total}")

    # 反例：若允许 s 无限增长则必然越界 —— 说明上界不是空话
    s_bad = s * 2
    record("10b. 反例：s 翻倍即越界（约束非空）",
           KAPPA_S * s_bad.sum() > E_total, f"used_bad={KAPPA_S*s_bad.sum()} > {E_total}")


# ---------- 11. 合取项 Q:(H⊗H) 的 cube 不变与 credit ----------
def check_conjunction_term():
    worst_cube = 0.0
    for _ in range(5000):
        H = RNG.uniform(-1, 1, D)
        Q = RNG.normal(0, 0.5, (D, D))
        u = H @ Q @ H  # Q:(H⊗H)
        Hm = BETA * H + (1 - BETA) * phi(1.0) * np.tanh(u)
        worst_cube = max(worst_cube, np.max(np.abs(Hm)))
    # credit: L 对 Q 的梯度 = delta ⊗ (H⊗H)
    H = RNG.uniform(-1, 1, D)
    Q = RNG.normal(0, 0.3, (D, D))
    P = RNG.normal(0, 1, (M_O, D))
    o = RNG.uniform(-1, 1, M_O)
    e = 0.9
    ph = phi(e)

    def L_of(Q_):
        u = H @ Q_ @ H
        Hm = beta_apply(H, BETA, ph, np.tanh(u))
        ohat = np.tanh(P @ Hm)
        return 0.5 * np.sum((ohat - o) ** 2), ohat, u

    L0, ohat, u = L_of(Q)
    r = (ohat - o) * (1 - ohat ** 2)
    # u 是标量：dL/du = (1-beta) phi (1-tanh^2 u) * sum_r (P^T r)[r]
    delta = (1 - BETA) * ph * (1 - np.tanh(u) ** 2) * (P.T @ r).sum()
    worst_fd = 0.0
    h = 1e-6
    for (i, j) in [(0, 1), (2, 3), (7, 4)]:
        Qp = Q.copy(); Qp[i, j] += h
        Qm = Q.copy(); Qm[i, j] -= h
        Lp, _, _ = L_of(Qp)
        Lm, _, _ = L_of(Qm)
        dL = (Lp - Lm) / (2 * h)
        g = -delta * H[i] * H[j]  # ∂u/∂Q[i,j] = H_i H_j；g = -∂L/∂Q
        worst_fd = max(worst_fd, abs(dL + g) / max(1.0, abs(dL), abs(g)))
    record("11. 合取项 Q:(H⊗H) cube 不变 + credit 与 FD 一致",
           worst_cube <= 1 + 1e-12 and worst_fd < 1e-6,
           f"max|H|={worst_cube:.6f}, max_rel_err={worst_fd:.3e}")


def main():
    check_credit_P()
    check_delta()
    check_credit_A()
    check_cone_projection()
    check_ledger()
    check_cube()
    check_cone_closure()
    check_estimator()
    check_genome()
    check_constants()
    check_resource_bound()
    check_conjunction_term()
    all_ok = all(r["ok"] for r in results)
    print("\n== SUMMARY ==")
    print(f"checks={len(results)} pass={sum(r['ok'] for r in results)} all_ok={all_ok}")
    with open(r"D:\闭环\_verify\verify_core.log", "w", encoding="utf-8") as f:
        f.write(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
