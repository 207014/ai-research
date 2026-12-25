"""C1 核心主体的世界：复用 T1 已冻结世界，动作由主体自己派生。

规格 `docs/C1-核心主体完全体-方案书.md` §3。

与 T1 的唯一差别是动作来源：

```text
T1 ：a(seed, step, stream) = 外部动作流（shared p=0.5 / skewed p=0.7）
C1 ：a(seed, tick)         = u64(seed, tick, TAG_ACTION) & 1      （主体按自己的 tick 派生）
```

因为 `u64(seed, tick, TAG_ACTION) & 1` 仍是 i.i.d. 均匀 0.5，C1 的**评价动作分布**
与 T1 预注册的 `evaluation_action_distribution = i.i.d. uniform 0.5` 一致，
所以 `manifests/T1_manifest.json` 的四个 floor 可以原样复用（不需要重算）。

世界本身（隐藏情境、观测分布）直接调用 `cno_runtime.t1.world.World`：
构造时会触发 T1 的 `spec.check_world_implementation`，把实现常量与预注册逐字段比对，
因此 C1 不可能悄悄用一个与 T1 不同的世界。
"""

from __future__ import annotations

from ..t1.world import (
    EPISODE_LENGTH,
    KIND_KNOWN_POSITIVE,
    KIND_NULL,
    Q_MATCH,
    Q_MISMATCH,
    World,
    u64,
)

TAG_ACTION = 23


class CoreWorld:
    """主体所处环境的纯函数视图（无 RNG 状态，可跨重启逐位复现）。"""

    def __init__(self, seed: int, kind: str = KIND_KNOWN_POSITIVE) -> None:
        self.seed = int(seed)
        self.kind = kind
        # 触发 T1 预注册绑定校验：实现常量与 manifest 不一致时这里就会抛 SpecError。
        self._world = World(self.seed, kind)
        self.episode_length = EPISODE_LENGTH

    # -- 主体能调用的接口 --------------------------------------------------

    def action(self, tick: int) -> int:
        """主体在 tick 上采取的动作（v1 策略 = 均匀随机，架构决定，见规格 §1）。"""
        return u64(self.seed, int(tick), TAG_ACTION) & 1

    def hidden(self, episode: int) -> int:
        """隐藏情境。只允许测试器/世界内部使用；主体代码不得调用（见 `observe`）。"""
        return self._world.hidden_state(episode)

    def observe(self, episode: int, step: int, action: int) -> int:
        """主体唯一可见的入口：给定 (episode, step, action)，只返回观测比特。

        隐藏情境在**世界内部**被使用，主体拿不到它——这样"主体不可见真值"是结构保证，
        不是一句注释。
        """
        hidden = self._world.hidden_state(episode)
        return self._world.observation(episode, step, hidden, action)

    def observation(self, episode: int, step: int, hidden: int, action: int) -> int:
        return self._world.observation(episode, step, hidden, action)

    # -- 复算工具 ----------------------------------------------------------

    def emission(self, hidden: int, action: int) -> float:
        return self._world.emission_prob(hidden, action)

    def action_random(self, tick: int) -> int:
        return self.action(tick)


__all__ = [
    "CoreWorld",
    "TAG_ACTION",
    "EPISODE_LENGTH",
    "KIND_KNOWN_POSITIVE",
    "KIND_NULL",
    "Q_MATCH",
    "Q_MISMATCH",
]
