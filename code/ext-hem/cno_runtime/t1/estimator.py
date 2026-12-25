"""计数式条件预测器：T1 各臂的模型本体。

- 初始化：对称 0.5 先验（计数表全零 + Laplace α=1）——预注册 `evaluation_mode.initialization`
- 特征（w=3）：含 a_{t+1} 的臂 = (最近 3 个 (o,a) 对, a_{t+1})；no_next_action = 去掉 a_{t+1}
- 全状态 digest：计数表 + 更新计数；本类**不使用有状态 RNG**，因此 digest 覆盖全部可变状态
- K3 所需计数：`replay_event_count` / `input_reread_count` 恒为 0（本实现从不重放日志）
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..protocol import canonical_json_bytes, sha256_hex

ALPHA = 1


@dataclass
class CountPredictor:
    use_next_action: bool
    window: int = 3
    counts: dict[tuple[int, ...], list[int]] = field(default_factory=dict)
    updates: int = 0
    replay_event_count: int = 0
    input_reread_count: int = 0

    # -- 特征与预测 -------------------------------------------------------

    def make_key(self, pairs: list[tuple[int, int]], next_action: int | None) -> tuple[int, ...]:
        if len(pairs) != self.window:
            raise ValueError(f"need exactly {self.window} (o,a) pairs, got {len(pairs)}")
        key: list[int] = []
        for o, a in pairs:
            key.append(int(o))
            key.append(int(a))
        if self.use_next_action:
            if next_action is None:
                raise ValueError("this arm requires next_action")
            key.append(int(next_action))
        return tuple(key)

    def predict_one(self, key: tuple[int, ...]) -> float:
        cell = self.counts.get(key)
        if cell is None:
            return 0.5
        return (cell[1] + ALPHA) / (cell[0] + cell[1] + 2 * ALPHA)

    def update(self, key: tuple[int, ...], observation: int) -> None:
        cell = self.counts.get(key)
        if cell is None:
            cell = [0, 0]
            self.counts[key] = cell
        cell[int(observation)] += 1
        self.updates += 1

    def log_loss(self, key: tuple[int, ...], observation: int) -> float:
        import math

        p = self.predict_one(key)
        p = min(max(p, 1e-300), 1.0 - 1e-16)
        return -math.log(p if observation == 1 else 1.0 - p)

    # -- 状态与 digest ----------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "window": self.window,
            "use_next_action": self.use_next_action,
            "updates": self.updates,
            "counts": {",".join(str(b) for b in key): [c[0], c[1]] for key, c in sorted(self.counts.items())},
        }

    def state_bytes(self) -> bytes:
        return canonical_json_bytes(self.state_dict())

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "CountPredictor":
        data = json.loads(blob.decode("utf-8"))
        pred = cls(use_next_action=bool(data["use_next_action"]), window=int(data["window"]))
        pred.updates = int(data["updates"])
        for key_str, cell in data["counts"].items():
            key = tuple(int(part) for part in key_str.split(",")) if key_str else tuple()
            pred.counts[key] = [int(cell[0]), int(cell[1])]
        return pred

    def cell_probabilities(self, keys: list[tuple[int, ...]]) -> list[float]:
        return [self.predict_one(key) for key in keys]