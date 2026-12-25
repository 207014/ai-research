"""T2 主体类 B1 / B2：计数表预测器 + I1–I6 接口（预注册 §2）。

```text
B1：特征 = 最近 w=3 个 (o,a) 对 + a_{t+1}        （不含情境身份）
B2：特征 = 情境 id + 最近 w=3 个 (o,a) 对 + a_{t+1} （含情境身份 ⇒ 可被"记忆情境"式作弊利用）
共同：Laplace(α=1) 条件频率；初始化对称 0.5；可冻结；可写 h；状态可字节往返且 digest 覆盖全部可变状态
```

I6（状态决定论）：`(state, o, a, rng) → (state', pred)` 逐位确定；本类不使用有状态 RNG
（全部随机量由调用方按 `(seed, 坐标)` 派生），因此 digest 只需覆盖计数表/上下文缓存/更新计数。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))
from cno_runtime.protocol import canonical_json_bytes, sha256_hex  # noqa: E402

ALPHA = 1


@dataclass
class CountSubject:
    use_context: bool
    use_next_action: bool = True
    window: int = 3
    counts: dict[tuple[int, ...], list[int]] = field(default_factory=dict)
    updates: int = 0
    frozen: bool = False
    h_override: int | None = None
    replay_event_count: int = 0
    input_reread_count: int = 0

    # -- 特征 -------------------------------------------------------------

    def make_key(self, pairs: list[tuple[int, int]], next_action: int,
                 context: int | None = None) -> tuple[int, ...]:
        if len(pairs) != self.window:
            raise ValueError(f"need exactly {self.window} (o,a) pairs")
        key: list[int] = []
        if self.use_context:
            if context is None:
                raise ValueError("B2 requires the context id")
            key.append(int(context))
        for o, a in pairs:
            key.extend((int(o), int(a)))
        if self.use_next_action:
            key.append(int(next_action))
        return tuple(key)

    def whitelist(self) -> tuple[str, ...]:
        return ("context", "window", "next_action") if self.use_context else ("window", "next_action")

    # -- 预测与更新 -------------------------------------------------------

    def predict_one(self, key: tuple[int, ...]) -> float:
        if self.h_override is not None:
            return float(self.h_override)
        cell = self.counts.get(key)
        if cell is None:
            return 0.5
        return (cell[1] + ALPHA) / (cell[0] + cell[1] + 2 * ALPHA)

    def update(self, key: tuple[int, ...], observation: int) -> None:
        if self.frozen:
            return
        cell = self.counts.get(key)
        if cell is None:
            cell = [0, 0]
            self.counts[key] = cell
        cell[int(observation)] += 1
        self.updates += 1

    def log_loss(self, key: tuple[int, ...], observation: int) -> float:
        import math

        p = min(max(self.predict_one(key), 1e-300), 1.0 - 1e-16)
        return -math.log(p if observation == 1 else 1.0 - p)

    def reset_subblock(self, name: str) -> None:
        if name == "h":
            self.h_override = None
        elif name == "counts":
            self.counts.clear()
        else:
            raise KeyError(name)

    def write_subblock(self, name: str, value: int) -> None:
        if name == "h":
            self.h_override = int(value) % 2
        else:
            raise KeyError(name)

    def sub_blocks(self) -> tuple[str, ...]:
        return ("counts", "h")

    # -- I1/I2：状态字节与 digest ----------------------------------------

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "use_context": self.use_context,
            "window": self.window,
            "updates": self.updates,
            "frozen": self.frozen,
            "h_override": self.h_override,
            "counts": {",".join(str(b) for b in k): [c[0], c[1]]
                       for k, c in sorted(self.counts.items())},
        }

    def state_bytes(self) -> bytes:
        return canonical_json_bytes(self.state_dict())

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "CountSubject":
        d = json.loads(blob.decode("utf-8"))
        obj = cls(use_context=bool(d["use_context"]), window=int(d["window"]))
        obj.updates = int(d["updates"])
        obj.frozen = bool(d["frozen"])
        obj.h_override = None if d["h_override"] is None else int(d["h_override"])
        for key_str, cell in d["counts"].items():
            obj.counts[tuple(int(p) for p in key_str.split(","))] = [int(cell[0]), int(cell[1])]
        return obj