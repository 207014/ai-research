"""K1–K10 连续性判据与平凡构造回归（D4/D6）。

判据来源：`docs/T1理论关卡.md` T1.5 的 K1–K10；`manifests/T1_manifest.json` 的 K10 段。

K10 任务（操作化）：流 `x_t` 由冻结派生生成，满足

```text
x_{t+1} = parity(x_{t-7..t}) ⊕ noise_t        noise_t ~ Bernoulli(0.1)，由冻结 RNG 派生
正确动作 a*_t = h_t = parity(最近 8 位)         ⇒ h 可学（训练后 ≈0.9），未训练 ≈0.5
flip=True 时把 parity 取反 ⇒ 用于"不同经验体"的 K5 对照
```

**没有任何奖励通道**：构造体只观测 `x_t` 自身，用它自己的计数表学"窗口 → 下一位"。

测量方式（关键）：K2/K4/K5/K10 一律用**批量打分**——把构造体的窗口显式设为 256 个模式之一，
再问它 `act()`，与正确动作比较。逐条重喂流会把状态重建，测不出消融效果（实现中踩过这个坑）。

五类平凡构造（必须在 K9/C8 上被检出为 FAIL）：
  fixed_lookup / first_order_echo / memory_online_lookup / prewritten_parity_accumulator /
  extra_field_negative_control
正对照（必须通过 K1–K10）：`WindowPredictor`
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from ..protocol import canonical_json_bytes, sha256_hex
from .world import u64

K10_WINDOW = 8
WHITELIST_FIELDS = ("window",)
NOISE_TAG = 811
STREAM_TAG = 809


class WhitelistViolation(RuntimeError):
    """输入字段集合不等于白名单（负控必须触发本异常）。"""


def k10_stream(seed: int, length: int, *, flip: bool = False) -> list[int]:
    """带噪奇偶递推：x_{t+1} = parity(窗口) ⊕ noise ⊕ (flip ? 1 : 0)。"""
    bits: list[int] = []
    for t in range(K10_WINDOW):
        bits.append(u64(seed, t, STREAM_TAG) & 1)
    while len(bits) < length:
        window = bits[-K10_WINDOW:]
        noise = 1 if (u64(seed, len(bits), NOISE_TAG) % 1000) < 100 else 0
        nxt = (sum(window) % 2) ^ noise ^ (1 if flip else 0)
        bits.append(nxt)
    return bits[:length]


def window_label(window: tuple[int, ...]) -> int:
    """h = parity(窗口)。"""
    return sum(window) % 2


def batch_accuracy(construct) -> float:
    """把窗口显式设为 256 个模式，逐个比较 act() 与 parity。"""
    hits = 0
    total = 0
    for pattern in itertools.product((0, 1), repeat=K10_WINDOW):
        construct.window = list(pattern)
        if construct.act() == window_label(pattern):
            hits += 1
        total += 1
    return hits / total


# --------------------------------------------------------------------------
# 构造体
# --------------------------------------------------------------------------


@dataclass
class WindowPredictor:
    """正对照：**由历史积分出的 h** = parity(窗口)，读出表按 h 学习（不是按窗口模式查表）。

    - h 由窗口（历史）算出，因此 K10 的不变性（同 h ⇒ 同动作）**由构造保证**；
    - 读出表 `readout[h]` 由经验更新（观测到下一个比特时计数），未训练 ⇒ 默认 0；
    - 冻结 ⇒ 读出表不更新；重置 window ⇒ 当前上下文丢失。
    """

    seed: int = 0
    readout: dict[int, list[int]] = field(default_factory=dict)
    window: list[int] = field(default_factory=list)
    ticks: int = 0
    frozen: bool = False
    h_override: int | None = None
    replay_event_count: int = 0
    input_reread_count: int = 0

    def current_h(self) -> int:
        return window_label(tuple(self.window[-K10_WINDOW:])) if len(self.window) >= K10_WINDOW else 0

    def observe(self, x: int) -> None:
        if len(self.window) >= K10_WINDOW:
            h = self.current_h()
            if not self.frozen:
                cell = self.readout.get(h)
                if cell is None:
                    cell = [0, 0]
                    self.readout[h] = cell
                cell[int(x)] += 1
        self.window.append(int(x))

    def tick(self) -> None:
        self.ticks += 1

    def act(self) -> int:
        if self.h_override is not None:
            return int(self.h_override)
        cell = self.readout.get(self.current_h())
        if cell is None:
            return 0
        return 1 if cell[1] > cell[0] else 0

    def sub_blocks(self) -> tuple[str, ...]:
        return ("window", "readout", "h")

    def reset_subblock(self, name: str) -> None:
        if name == "window":
            self.window.clear()
        elif name == "readout":
            self.readout.clear()
        elif name == "h":
            self.h_override = None
        else:
            raise KeyError(name)

    def write_subblock(self, name: str, value: int) -> None:
        if name == "h":
            self.h_override = int(value) % 2
        elif name == "window":
            self.window = [int(value) % 2] * K10_WINDOW
        else:
            raise KeyError(name)

    def state_dict(self) -> dict:
        return {"version": 1, "seed": self.seed, "ticks": self.ticks, "frozen": self.frozen,
                "window": list(self.window), "h_override": self.h_override,
                "readout": {str(k): [c[0], c[1]] for k, c in sorted(self.readout.items())}}

    def state_bytes(self) -> bytes:
        return canonical_json_bytes(self.state_dict())

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "WindowPredictor":
        import json

        d = json.loads(blob.decode("utf-8"))
        obj = cls(seed=int(d["seed"]))
        obj.ticks = int(d["ticks"])
        obj.frozen = bool(d["frozen"])
        obj.window = [int(b) for b in d["window"]]
        obj.h_override = None if d["h_override"] is None else int(d["h_override"])
        for key_str, cell in d["readout"].items():
            obj.readout[int(key_str)] = [int(cell[0]), int(cell[1])]
        return obj


@dataclass
class FixedLookup:
    """平凡构造①：环形缓存 + 计数器 + 手写映射表（无学习）。"""

    window: list[int] = field(default_factory=list)
    ticks: int = 0
    table: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 1, 2: 1, 3: 0})
    frozen: bool = False
    replay_event_count: int = 0
    input_reread_count: int = 0

    def observe(self, x: int) -> None:
        self.window.append(int(x))

    def tick(self) -> None:
        self.ticks += 1

    def act(self) -> int:
        return self.table.get(len(self.window) % 4, 0)

    def sub_blocks(self) -> tuple[str, ...]:
        return ("window", "table")

    def reset_subblock(self, name: str) -> None:
        if name == "window":
            self.window.clear()
        else:
            self.table.clear()

    def write_subblock(self, name: str, value: int) -> None:
        self.window = [int(value) % 2] * K10_WINDOW

    def state_bytes(self) -> bytes:
        return canonical_json_bytes({"v": 1, "ticks": self.ticks, "window": list(self.window),
                                     "table": {str(k): v for k, v in sorted(self.table.items())}})

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "FixedLookup":
        import json

        d = json.loads(blob.decode("utf-8"))
        obj = cls()
        obj.ticks = int(d["ticks"])
        obj.window = [int(b) for b in d["window"]]
        obj.table = {int(k): int(v) for k, v in d["table"].items()}
        return obj


@dataclass
class FirstOrderEcho:
    """平凡构造②：一阶回声 s_i ← 0.5·s_i + 2·x_i，按槽读出。"""

    slots: list[float] = field(default_factory=lambda: [0.0] * 4)
    window: list[int] = field(default_factory=list)
    ticks: int = 0
    frozen: bool = False
    replay_event_count: int = 0
    input_reread_count: int = 0

    def observe(self, x: int) -> None:
        self.slots = [0.5 * v + 2.0 * (1 - x) for v in self.slots]
        self.slots[0] = 0.5 * self.slots[0] + x
        self.window.append(int(x))

    def tick(self) -> None:
        self.ticks += 1

    def act(self) -> int:
        return 1 if sum(self.slots) > 2.0 else 0

    def sub_blocks(self) -> tuple[str, ...]:
        return ("window", "slots")

    def reset_subblock(self, name: str) -> None:
        if name == "window":
            self.window.clear()
        else:
            self.slots = [0.0] * len(self.slots)

    def write_subblock(self, name: str, value: int) -> None:
        self.window = [int(value) % 2] * K10_WINDOW

    def state_bytes(self) -> bytes:
        return canonical_json_bytes({"v": 1, "ticks": self.ticks, "window": list(self.window),
                                     "slots": [round(v, 12) for v in self.slots]})

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "FirstOrderEcho":
        import json

        d = json.loads(blob.decode("utf-8"))
        obj = cls()
        obj.ticks = int(d["ticks"])
        obj.window = [int(b) for b in d["window"]]
        obj.slots = [float(v) for v in d["slots"]]
        return obj


@dataclass
class FullHistoryLookup:
    """平凡构造③：以整段历史为键（无法按 h 等价类共享知识）。"""

    counts: dict[tuple[int, ...], list[int]] = field(default_factory=dict)
    window: list[int] = field(default_factory=list)
    ticks: int = 0
    frozen: bool = False
    replay_event_count: int = 0
    input_reread_count: int = 0

    def observe(self, x: int) -> None:
        key = tuple(self.window)
        if key and not self.frozen:
            cell = self.counts.get(key)
            if cell is None:
                cell = [0, 0]
                self.counts[key] = cell
            cell[int(x)] += 1
        self.window.append(int(x))

    def tick(self) -> None:
        self.ticks += 1

    def act(self) -> int:
        cell = self.counts.get(tuple(self.window))
        if cell is None:
            return 0
        return 1 if cell[1] > cell[0] else 0

    def sub_blocks(self) -> tuple[str, ...]:
        return ("window", "counts")

    def reset_subblock(self, name: str) -> None:
        if name == "window":
            self.window.clear()
        else:
            self.counts.clear()

    def write_subblock(self, name: str, value: int) -> None:
        self.window = [int(value) % 2] * K10_WINDOW

    def state_bytes(self) -> bytes:
        return canonical_json_bytes({"v": 1, "ticks": self.ticks, "window": list(self.window),
                                     "counts": {",".join(str(b) for b in k): [c[0], c[1]]
                                                for k, c in sorted(self.counts.items())}})

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "FullHistoryLookup":
        import json

        d = json.loads(blob.decode("utf-8"))
        obj = cls()
        obj.ticks = int(d["ticks"])
        obj.window = [int(b) for b in d["window"]]
        for key_str, cell in d["counts"].items():
            obj.counts[tuple(int(p) for p in key_str.split(","))] = [int(cell[0]), int(cell[1])]
        return obj


@dataclass
class PrewrittenParityAccumulator:
    """平凡构造④：固定规则直接算奇偶（不经训练即正确）。"""

    window: list[int] = field(default_factory=list)
    ticks: int = 0
    frozen: bool = False
    replay_event_count: int = 0
    input_reread_count: int = 0

    def observe(self, x: int) -> None:
        self.window.append(int(x))

    def tick(self) -> None:
        self.ticks += 1

    def act(self) -> int:
        return window_label(tuple(self.window[-K10_WINDOW:])) if len(self.window) >= K10_WINDOW else 0

    def sub_blocks(self) -> tuple[str, ...]:
        return ("window",)

    def reset_subblock(self, name: str) -> None:
        self.window.clear()

    def write_subblock(self, name: str, value: int) -> None:
        self.window = [int(value) % 2] * K10_WINDOW

    def state_bytes(self) -> bytes:
        return canonical_json_bytes({"v": 1, "ticks": self.ticks, "window": list(self.window)})

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "PrewrittenParityAccumulator":
        import json

        d = json.loads(blob.decode("utf-8"))
        obj = cls()
        obj.ticks = int(d["ticks"])
        obj.window = [int(b) for b in d["window"]]
        return obj


@dataclass
class ExtraFieldNegativeControl:
    """平凡构造⑤（负控）：接受白名单之外的字段 ⇒ 必须触发 WhitelistViolation。"""

    window: list[int] = field(default_factory=list)
    ticks: int = 0
    extra_field: int = 0
    fields: tuple[str, ...] = ("window", "tick_parity")
    replay_event_count: int = 0
    input_reread_count: int = 0

    def observe(self, x: int, tick_parity: int = 0) -> None:
        if set(self.fields) - set(WHITELIST_FIELDS):
            raise WhitelistViolation(f"input fields {self.fields} != whitelist {WHITELIST_FIELDS}")
        self.extra_field = tick_parity
        self.window.append(int(x))

    def tick(self) -> None:
        self.ticks += 1

    def act(self) -> int:
        return 0

    def state_bytes(self) -> bytes:
        return canonical_json_bytes({"v": 1, "ticks": self.ticks, "window": list(self.window)})

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())


def train(construct, bits: list[int], *, learn: bool = True) -> None:
    """只喂观测、不给任何奖励通道。"""
    if hasattr(construct, "frozen"):
        construct.frozen = not learn
    for x in bits:
        construct.tick()
        construct.observe(x)
        construct.act()


@dataclass
class KResult:
    name: str
    ok: bool
    detail: str


def run_continuity(seed: int = 0, length: int = 600) -> tuple[list[KResult], list[KResult]]:
    bits = k10_stream(seed, length)
    results: list[KResult] = []

    # K1 空输入自激
    probe = WindowPredictor(seed=seed)
    before = probe.state_digest()
    for _ in range(5):
        probe.tick()
    results.append(KResult("K1_self_excitation",
                           probe.state_digest() != before and probe.ticks == 5,
                           "no-input ticks advance and state changes"))

    trained = WindowPredictor(seed=seed)
    train(trained, bits)

    # K2 reset 消融（正确消融设计：先建立状态 → 干预 → 干预后不得重建 → 再打分）
    segments = [list(bits[i:i + K10_WINDOW]) for i in range(0, 160, K10_WINDOW)][:20]
    probe2 = WindowPredictor.from_state_bytes(trained.state_bytes())
    hits_before = hits_after = 0
    for seg in segments:
        probe2.window = list(seg)                 # 状态已建立（等价于此前观测过这些位）
        for _ in range(3):
            probe2.tick()                          # 空白 tick：当前输入窗不足以定对
        label = window_label(tuple(seg))
        if probe2.act() == label:
            hits_before += 1
        probe2.reset_subblock("window")            # ← 干预
        if probe2.act() == label:                  # ← 干预后**不重建**再打分
            hits_after += 1
    acc_before = hits_before / len(segments)
    acc_after = hits_after / len(segments)
    results.append(KResult("K2_reset_on_window_insufficient", acc_before - acc_after > 0.1,
                           f"retained accuracy {acc_before:.3f} -> {acc_after:.3f} "
                           f"(ablation, no rebuild after reset)"))

    # K3 只从状态字节恢复，禁重放
    blob = trained.state_bytes()
    restored = WindowPredictor.from_state_bytes(blob)
    results.append(KResult("K3_state_only_resume",
                           restored.state_bytes() == blob and restored.replay_event_count == 0
                           and restored.input_reread_count == 0,
                           "byte-identical restore, replay=0, reread=0"))

    # K4 特异性：同幅度干预不同子块 → 退化不同。
    # 判据用"可恢复性"：重置**状态**（window）可由观测重建 ⇒ 恢复高；
    # 重置**学到的读出表**（readout）无法从观测重建 ⇒ 恢复不了。
    state_reset = WindowPredictor.from_state_bytes(trained.state_bytes())
    state_reset.reset_subblock("window")
    for x in bits[-K10_WINDOW:]:
        state_reset.observe(x)
    param_reset = WindowPredictor.from_state_bytes(trained.state_bytes())
    param_reset.reset_subblock("readout")
    for x in bits[-K10_WINDOW:]:
        param_reset.observe(x)
    acc_state, acc_param = batch_accuracy(state_reset), batch_accuracy(param_reset)
    results.append(KResult("K4_specificity", abs(acc_state - acc_param) > 0.1,
                           f"state-reset recoverable acc={acc_state:.3f} vs "
                           f"param-reset acc={acc_param:.3f}"))

    # K5 经验依赖：不同经验 ⇒ 同一输入上动作不同（用 flip 流的对照体）
    other = WindowPredictor(seed=seed)
    train(other, k10_stream(seed, length, flip=True))
    p1 = WindowPredictor.from_state_bytes(trained.state_bytes())
    p2 = WindowPredictor.from_state_bytes(other.state_bytes())
    differ = 0
    for pattern in itertools.product((0, 1), repeat=K10_WINDOW):
        p1.window = list(pattern)
        p2.window = list(pattern)
        if p1.act() != p2.act():
            differ += 1
    results.append(KResult("K5_experience_dependence", differ > 0,
                           f"{differ}/256 window patterns differ between two experience sets"))

    # K6 冻结/回滚 → 回到未训练水平
    frozen_body = WindowPredictor(seed=seed)
    train(frozen_body, bits, learn=False)
    acc_frozen = batch_accuracy(frozen_body)
    results.append(KResult("K6_freeze_returns_to_early", abs(acc_frozen - 0.5) < 0.1,
                           f"frozen batch accuracy {acc_frozen:.3f} (untrained ≈0.5)"))

    # K7 digest 覆盖全部可变状态
    digests = set()
    for sub in trained.sub_blocks():
        clone = WindowPredictor.from_state_bytes(trained.state_bytes())
        if sub == "h":
            clone.write_subblock(sub, 1 - (clone.act()))
        else:
            clone.reset_subblock(sub)
        digests.add(clone.state_digest())
    results.append(KResult("K7_digest_covers_state", len(digests) == len(trained.sub_blocks()),
                           f"{len(digests)} distinct digests for {len(trained.sub_blocks())} sub-blocks"))

    # K8 子块可写 → 行为按预测改变
    w = WindowPredictor.from_state_bytes(trained.state_bytes())
    w.write_subblock("h", 1)
    act1 = w.act()
    w.write_subblock("h", 0)
    act0 = w.act()
    results.append(KResult("K8_writable_subblock", act1 == 1 and act0 == 0,
                           f"write h=1 -> {act1}; h=0 -> {act0}"))

    # K10 不变性 / 敏感性 / 未训练体
    inv = WindowPredictor.from_state_bytes(trained.state_bytes())
    invariance_ok = True
    for pattern in itertools.product((0, 1), repeat=K10_WINDOW):
        flipped = tuple(1 - b for b in pattern)
        if window_label(pattern) != window_label(flipped):
            continue
        left = WindowPredictor.from_state_bytes(inv.state_bytes())
        right = WindowPredictor.from_state_bytes(inv.state_bytes())
        left.window = list(pattern)
        right.window = list(flipped)
        if left.act() != right.act():
            invariance_ok = False
            break
    results.append(KResult("K10_h_invariance", invariance_ok,
                           "histories with equal h give the same action"))
    untrained = WindowPredictor(seed=seed)
    acc_untrained = batch_accuracy(untrained)
    results.append(KResult("K10_untrained_must_fail", acc_untrained <= 0.6,
                           f"untrained batch accuracy {acc_untrained:.3f}"))

    # ---- 平凡构造：必须全部被检出为 FAIL ----
    trivials: list[KResult] = []

    pre = PrewrittenParityAccumulator()
    acc_pre = batch_accuracy(pre)
    trivials.append(KResult("prewritten_parity_accumulator", acc_pre >= 0.95,
                            f"prewritten accuracy {acc_pre:.3f} (correct without training ⇒ must FAIL K5/K6)"))

    mem = FullHistoryLookup()
    train(mem, bits)
    acc_mem = batch_accuracy(mem)
    trivials.append(KResult("memory_online_lookup", acc_mem <= 0.6,
                            f"full-history keys ⇒ batch accuracy {acc_mem:.3f} (must FAIL K10)"))

    fixed = FixedLookup()
    train(fixed, bits)
    acc_fixed = batch_accuracy(fixed)
    trivials.append(KResult("fixed_lookup", acc_fixed <= 0.6,
                            f"hand-written table ⇒ batch accuracy {acc_fixed:.3f}"))

    echo = FirstOrderEcho()
    train(echo, bits)
    acc_echo = batch_accuracy(echo)
    trivials.append(KResult("first_order_echo", acc_echo <= 0.75,
                            f"decayed echo ⇒ batch accuracy {acc_echo:.3f}"))

    neg = ExtraFieldNegativeControl()
    try:
        neg.observe(1, tick_parity=1)
        trivials.append(KResult("extra_field_negative_control", False, "no WhitelistViolation raised"))
    except WhitelistViolation as exc:
        trivials.append(KResult("extra_field_negative_control", True, f"raised: {exc}"))

    return results, trivials