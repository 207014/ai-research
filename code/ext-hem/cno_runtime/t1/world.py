"""最小世界 v3-2：动作效应方向依赖隐藏上下文。

预注册依据：`manifests/T1_manifest.json` revision 11 的 `world` 段。

被钉死的派生规则（原生实现与第三方复算都必须逐位一致）：

```text
u64(*parts)   = splitmix64  派生（整数，跨平台/版本稳定，无 RNG 状态需要保存）
S(seed, ep)   = u64(seed, ep, TAG_S) & 1                     （每 episode 均匀，episode 内固定）
o(seed, ep, t, S, a) = 1 if u01(seed, ep, t, TAG_O) < q(S,a) else 0
a(seed, t, stream)   = 1 if u01(seed, t, TAG_A, stream_tag) < p_action(stream) else 0
  shared 流：p = 0.5（learning / no_next_action / frozen_learning 共用 → 逐位配对）
             与**评价**动作分布一致；若改为 0.7，no_next 臂到不了 ln2（实测落到 0.6739549152）
  skewed 流：p = 0.7（random_action 专用，承担跨分布对照）
q(S,a) = 0.8 if a == S else 0.2 ; null 世界 q ≡ 0.5
```

**不使用有状态 RNG**：全部随机量都是 `(seed, 坐标, tag)` 的纯函数，
因此①同一动作序列在不同臂上得到逐位相同的观测；②不需要把 RNG 状态写进 digest；
③任何第三方按同一派生规则可逐位复算（G6b 实测 12006 位 0 差异）。
"""

from __future__ import annotations

from dataclasses import dataclass

from . import spec

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15

TAG_S = 11
TAG_O = 13
TAG_A = 17

STREAM_SHARED = "shared"
STREAM_SKEWED = "skewed"
_P_ACTION = {STREAM_SHARED: 0.5, STREAM_SKEWED: 0.7}

KIND_KNOWN_POSITIVE = "known_positive"
KIND_NULL = "null"

Q_MATCH = 0.8
Q_MISMATCH = 0.2
WINDOW_W = 3
WARMUP_STEPS = 3
EPISODE_LENGTH = 96


def u64(*parts: int) -> int:
    """splitmix64 的确定性派生：同一组 parts 永远给同一个 64 位整数。"""
    x = GOLDEN
    for part in parts:
        x = (x + (int(part) & MASK64) + GOLDEN) & MASK64
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        x = z ^ (z >> 31)
    return x


def u01(*parts: int) -> float:
    """[0,1) 均匀量：u64 除以 2^64。"""
    return u64(*parts) / float(1 << 64)


@dataclass(frozen=True)
class World:
    seed: int
    kind: str = KIND_KNOWN_POSITIVE

    def __post_init__(self) -> None:
        if self.kind not in (KIND_KNOWN_POSITIVE, KIND_NULL):
            raise ValueError(f"unknown world kind: {self.kind}")
        spec.check_world_implementation(
            q_match=Q_MATCH,
            q_mismatch=Q_MISMATCH,
            window_w=WINDOW_W,
            warmup=WARMUP_STEPS,
            episode_length=EPISODE_LENGTH,
        )

    # -- 世界真值 --------------------------------------------------------

    def emission_prob(self, hidden: int, action: int) -> float:
        if self.kind == KIND_NULL:
            return 0.5
        return Q_MATCH if action == hidden else Q_MISMATCH

    def hidden_state(self, episode: int) -> int:
        return u64(self.seed, episode, TAG_S) & 1

    def observation(self, episode: int, step: int, hidden: int, action: int) -> int:
        prob_one = self.emission_prob(hidden, action)
        return 1 if u01(self.seed, episode, step, TAG_O) < prob_one else 0

    def action(self, step: int, stream: str = STREAM_SHARED) -> int:
        if stream not in _P_ACTION:
            raise ValueError(f"unknown action stream: {stream}")
        return 1 if u01(self.seed, step, TAG_A, _stream_tag(stream)) < _P_ACTION[stream] else 0

    # -- 诊断 ------------------------------------------------------------

    def action_total_variation(self) -> float:
        """C1 量：同 S 换动作时 o 分布的总变差（known-positive = 0.6；null = 0）。"""
        if self.kind == KIND_NULL:
            return 0.0
        return abs(Q_MATCH - Q_MISMATCH)

    def action_specific_information(self, uniform_actions: bool = True) -> float:
        """I(O;A|S)：均匀动作下 = ln2 − H_b(0.2) = 0.1927448…；null 世界为 0。"""
        if self.kind == KIND_NULL:
            return 0.0
        import math

        def hb(p: float) -> float:
            return 0.0 if p in (0.0, 1.0) else -(p * math.log(p) + (1 - p) * math.log(1 - p))

        return math.log(2) - hb(Q_MISMATCH)


def _stream_tag(stream: str) -> int:
    return 101 if stream == STREAM_SHARED else 103


def episode_actions(seed: int, step: int, stream: str = STREAM_SHARED) -> int:
    """无状态动作查询（供精确复算与第三方比对使用）。"""
    return 1 if u01(seed, step, TAG_A, _stream_tag(stream)) < _P_ACTION[stream] else 0