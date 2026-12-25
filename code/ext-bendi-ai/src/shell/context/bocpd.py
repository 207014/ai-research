# -*- coding: utf-8 -*-
"""BOCPD 变点检测（D3 §5 / D6 / S11）：Adams & MacKay 在线贝叶斯变点。
数学与 vendor event_slicer 逐位一致（NIG 共轭高斯、Welford 充分统计、
常数 hazard、r=0 读变点后验、截断合并、w_min 门）；差分测试锁定。
脱耦点（D6）：输入改为直接标量（任务语义距离），去掉视觉帧字典、
PrecisionTracker、tick/gap 状态机（轮次天然连续）。
冻结值（S2 沿用）：hazard=0.01 / theta_cp=0.3 / r_max=100 / w_min=5。
"""
import math

SCHEMA = "bocpd-scalar-v1"

_DEFAULT_HAZARD = 0.01
_DEFAULT_THETA_CP = 0.3
_DEFAULT_R_MAX = 100
_DEFAULT_W_MIN = 5
_DEFAULT_MU0 = 0.0
_DEFAULT_KAPPA0 = 1.0
_DEFAULT_ALPHA0 = 1.0
_DEFAULT_BETA0 = 0.1


def welford_update(stats, x):
    n, mean, m2 = stats
    n += 1
    delta = x - mean
    mean += delta / n
    m2 += delta * (x - mean)
    return (n, mean, m2)


def welford_merge(a, wa, b, wb):
    if wa <= 0.0 and wb <= 0.0:
        return (0, 0.0, 0.0)
    if wa <= 0.0:
        return b
    if wb <= 0.0:
        return a
    n1, mean_1, s1 = a
    n2, mean_2, s2 = b
    total = wa + wb
    k1 = n1 * wa / total if n1 else wa
    k2 = n2 * wb / total if n2 else wb
    k = k1 + k2
    mean = (k1 * mean_1 + k2 * mean_2) / k
    merged_m2 = (s1 * wa / total + s2 * wb / total
                 + k1 * k2 / k * (mean_1 - mean_2) ** 2)
    return (int(round(k)), mean, merged_m2)


class ChangeDetector:
    """标量 BOCPD。observe(x) 逐轮喂语义距离，返回变点判定。"""

    def __init__(self, *, hazard=_DEFAULT_HAZARD, theta_cp=_DEFAULT_THETA_CP,
                 r_max=_DEFAULT_R_MAX, w_min=_DEFAULT_W_MIN,
                 mu0=_DEFAULT_MU0, kappa0=_DEFAULT_KAPPA0,
                 alpha0=_DEFAULT_ALPHA0, beta0=_DEFAULT_BETA0):
        if not 0.0 < float(hazard) < 1.0 or not 0.0 < float(theta_cp) <= 1.0:
            raise ValueError("hazard/theta_cp 须为概率值")
        if (int(r_max) < 2 or int(w_min) < 1 or float(kappa0) <= 0
                or float(alpha0) <= 0 or float(beta0) <= 0):
            raise ValueError("r_max>=2, w_min>=1, NIG 超参为正")
        self._hazard = float(hazard)
        self._theta_cp = float(theta_cp)
        self._r_max = int(r_max)
        self._w_min = int(w_min)
        self._mu0, self._kappa0 = float(mu0), float(kappa0)
        self._alpha0, self._beta0 = float(alpha0), float(beta0)
        self._post = [1.0] + [0.0] * self._r_max
        self._stats = [(0, 0.0, 0.0)] * (self._r_max + 1)
        self._n = 0
        self._frames_since_cp = 0
        self._skipped = 0

    def _log_predictive(self, stats, x):
        n, mean, m2 = stats
        kappa = self._kappa0 + n
        mu = (self._kappa0 * self._mu0 + n * mean) / kappa
        alpha = self._alpha0 + 0.5 * n
        beta = (self._beta0 + 0.5 * m2
                + self._kappa0 * n * (mean - self._mu0) ** 2 / (2.0 * kappa))
        nu = 2.0 * alpha
        s2 = beta * (kappa + 1.0) / (alpha * kappa)
        z = (x - mu) / math.sqrt(s2)
        return (math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0)
                - 0.5 * math.log(nu * math.pi * s2)
                - 0.5 * (nu + 1.0) * math.log1p(z * z / nu))

    def observe(self, x):
        """喂一个标量信号。返回 dict(n/signal/cp_posterior/changepoint/skipped)。"""
        self._n += 1
        if not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            self._skipped += 1
            return {"n": self._n, "signal": None, "cp_posterior": None,
                    "changepoint": False, "skipped": True}
        signal = float(x)
        log_p = [self._log_predictive(st, signal) for st in self._stats]
        shift = max(log_p)
        p = [math.exp(lp - shift) for lp in log_p]
        cp_mass = self._hazard * p[0]
        growth = [(1.0 - self._hazard) * p[r] * self._post[r]
                  for r in range(self._r_max + 1)]
        new_post = [0.0] * (self._r_max + 1)
        new_post[0] = cp_mass
        total = cp_mass
        for r in range(self._r_max):
            new_post[r + 1] = growth[r]
            total += growth[r]
        new_post[self._r_max] += growth[self._r_max]
        total += growth[self._r_max]
        if not math.isfinite(total) or total <= 0.0:
            self._skipped += 1
            return {"n": self._n, "signal": signal, "cp_posterior": None,
                    "changepoint": False, "skipped": True}
        cp_posterior = new_post[0] / total
        changepoint = (cp_posterior > self._theta_cp
                       and self._frames_since_cp >= self._w_min)
        if changepoint:
            self._post = [0.0] * (self._r_max + 1)
            self._post[1] = 1.0
            self._stats = ([(0, 0.0, 0.0), welford_update((0, 0.0, 0.0), signal)]
                           + [(0, 0.0, 0.0)] * (self._r_max - 1))
            self._frames_since_cp = 1
        else:
            self._post = [value / total for value in new_post]
            new_stats = [(0, 0.0, 0.0)]
            for r in range(self._r_max - 1):
                new_stats.append(welford_update(self._stats[r], signal))
            new_stats.append(welford_merge(
                welford_update(self._stats[self._r_max - 1], signal),
                growth[self._r_max - 1],
                welford_update(self._stats[self._r_max], signal),
                growth[self._r_max]))
            self._stats = new_stats
            self._frames_since_cp += 1
        return {"n": self._n, "signal": signal, "cp_posterior": cp_posterior,
                "changepoint": changepoint, "skipped": False}

    def to_dict(self):
        return {"schema": SCHEMA, "hazard": self._hazard,
                "theta_cp": self._theta_cp, "r_max": self._r_max,
                "w_min": self._w_min, "mu0": self._mu0, "kappa0": self._kappa0,
                "alpha0": self._alpha0, "beta0": self._beta0,
                "post": list(self._post),
                "stats": [[n, m, s] for n, m, s in self._stats],
                "n": self._n, "frames_since_cp": self._frames_since_cp,
                "skipped": self._skipped}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or value.get("schema") != SCHEMA:
            raise ValueError("bocpd payload 版本不对")
        d = cls(hazard=float(value["hazard"]), theta_cp=float(value["theta_cp"]),
                r_max=int(value["r_max"]), w_min=int(value["w_min"]),
                mu0=float(value["mu0"]), kappa0=float(value["kappa0"]),
                alpha0=float(value["alpha0"]), beta0=float(value["beta0"]))
        post = [float(v) for v in value["post"]]
        if len(post) != d._r_max + 1:
            raise ValueError("post 长度漂移")
        d._post = post
        d._stats = [(int(n), float(m), float(s)) for n, m, s in value["stats"]]
        d._n = int(value["n"])
        d._frames_since_cp = int(value["frames_since_cp"])
        d._skipped = int(value["skipped"])
        return d
