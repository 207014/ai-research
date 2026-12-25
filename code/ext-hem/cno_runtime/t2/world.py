"""T2 多情境世界：8 情境 → 2 个平衡类；训练情境与 holdout 情境不相交。

预注册依据：`docs/T2理论关卡.md` v2 的 §3 + `manifests/T2_manifest.json`。

```text
情境 c ∈ {0..7}，映射到 2 个类：CLASS_OF_CONTEXT = (0,1,0,1, 1,0,1,0)   （4/4 平衡）
  TRAIN_CONTEXTS = (0,1,2,3) → 类 (0,1,0,1)     HOLDOUT_CONTEXTS = (4,5,6,7) → 类 (1,0,1,0)
类 = 隐藏量，**不直接可见**，必须由历史积分得到
动作 a ∈ {0,1}；p(o=1 | 类, a) = 0.8 if a == 类 else 0.2
派生：复用 T1 的无状态 splitmix（`cno_runtime.t1.world.u64/u01`），坐标含 (seed, episode, step, tag)
情境抽取用**独立流**（tag=CTX），与 episode 序号无函数关系（禁止 `episode % 8` 之类）
"""
from __future__ import annotations

from dataclasses import dataclass

from ..t1.world import TAG_A, TAG_O, STREAM_SHARED, STREAM_SKEWED, u01, u64

CLASS_OF_CONTEXT = (0, 1, 0, 1, 1, 0, 1, 0)
TRAIN_CONTEXTS = (0, 1, 2, 3)
HOLDOUT_CONTEXTS = (4, 5, 6, 7)

TAG_CTX = 71
TAG_S = 73

Q_MATCH = 0.8
Q_MISMATCH = 0.2
WINDOW_W = 3
WARMUP_STEPS = 3
EPISODE_LENGTH = 96


def class_of_context(context: int) -> int:
    return CLASS_OF_CONTEXT[context]


def q(cls: int, action: int) -> float:
    return Q_MATCH if action == cls else Q_MISMATCH


@dataclass(frozen=True)
class MultiContextWorld:
    seed: int
    contexts: tuple[int, ...] = TRAIN_CONTEXTS
    flip: bool = False          # T-label：把"类→正确动作"的映射置换（必须重训，不能只翻评价目标）

    def __post_init__(self) -> None:
        if set(self.contexts) & set(TRAIN_CONTEXTS) and set(self.contexts) & set(HOLDOUT_CONTEXTS):
            raise ValueError("train and holdout contexts must not overlap")

    def correct_action(self, cls: int) -> int:
        return (1 - cls) if self.flip else cls

    def emission_prob(self, cls: int, action: int) -> float:
        return Q_MATCH if action == self.correct_action(cls) else Q_MISMATCH

    def context_of(self, episode: int) -> int:
        """情境抽取：独立流 + 哈希派生（不是 episode 的线性函数）。"""
        return self.contexts[u64(self.seed, episode, TAG_CTX) % len(self.contexts)]

    def class_of(self, episode: int) -> int:
        return class_of_context(self.context_of(episode))

    def observation_hidden_state(self, episode: int) -> int:
        """本世界没有额外的隐藏态；保留接口以与 T1 对齐（返回类）。"""
        return self.class_of(episode)

    def action(self, global_step: int, stream: str = STREAM_SHARED) -> int:
        prob = 0.5 if stream == STREAM_SHARED else 0.7
        tag = 101 if stream == STREAM_SHARED else 103
        return 1 if u01(self.seed, global_step, TAG_A, tag) < prob else 0

    def observation(self, episode: int, step: int, cls: int, action: int) -> int:
        prob = self.emission_prob(cls, action)
        return 1 if u01(self.seed, episode, step, TAG_O) < prob else 0


def episode_actions(seed: int, step: int, stream: str = STREAM_SHARED) -> int:
    """无状态动作查询（第三方逐位复算用）。"""
    prob = 0.5 if stream == STREAM_SHARED else 0.7
    tag = 101 if stream == STREAM_SHARED else 103
    return 1 if u01(seed, step, TAG_A, tag) < prob else 0


__all__ = [
    "CLASS_OF_CONTEXT", "TRAIN_CONTEXTS", "HOLDOUT_CONTEXTS", "WINDOW_W", "WARMUP_STEPS",
    "EPISODE_LENGTH", "MultiContextWorld", "class_of_context", "q", "episode_actions",
    "STREAM_SHARED", "STREAM_SKEWED",
]