# -*- coding: utf-8 -*-
"""只读分相计时（工作包 2026-09-22 §C）。

**为什么有它**：真机同根内"周期间隔中位 2.7 → 23 s"，而观察/派发/判定这三段
都没有变慢的机制。在动手之前必须先把"一个周期的时间到底花在哪一段"变成可复算
的数字——否则按猜测去优化会修错东西（§10.2 的教训）。

**它是什么**：一个有界的 `time.perf_counter()` 差值累加器，外加一圈有界的
逐周期分相记录。**只读观测**：不参与任何选择、授权、派发、生长或判定，不写
任何新文件，不改任何事件 schema；汇总经**既有**运行摘要（`subject_state()`）
与既有 live 周期记录（`observe_live_cycles`）暴露。

**口径纪律**：一律用 `time.perf_counter()`（单调、不受系统时钟调整影响）。
**绝不**用 `monotonic_ns` 做跨段排序/比较（坑 11：跨段不可比，尺子曾因此算出
68 小时的"周期"）。
"""
from __future__ import annotations

import math
import statistics
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Sequence

PHASE_TIMING_SCHEMA = "production-phase-timing-v1"

# 逐相位保留的样本数上限（用于 p50/p90）。320 周期的真机一轮远低于此上限；
# 超出后只保留最近的一半，绝不无界增长。
DEFAULT_MAX_SAMPLES_PER_PHASE = 100_000
# 逐周期记录的条数上限（运行摘要里要能装下，内存必须有界）。
DEFAULT_MAX_CYCLE_RECORDS = 4096


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    """最近秩分位数（与运行期既有的 `_quantile` 同口径：小样本不插值）。"""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    index = max(0, min(len(ordered) - 1,
                       int(math.ceil(fraction * len(ordered))) - 1))
    return float(ordered[index])


class PhaseTiming:
    """有界、可复算的分相计时累加器（**只读观测**，不改变任何行为）。

    - ``observe(name, seconds)``：记一次相位耗时；
    - ``record_cycle(record)``：记一条逐周期分相记录（有界环形）；
    - ``summary()``：给运行摘要的只读视图（逐相位 count/total/mean/max/p50/p90
      + 逐周期记录）。
    """

    def __init__(self, *, max_samples_per_phase: int = DEFAULT_MAX_SAMPLES_PER_PHASE,
                 max_cycle_records: int = DEFAULT_MAX_CYCLE_RECORDS) -> None:
        if not isinstance(max_samples_per_phase, int) or max_samples_per_phase <= 0:
            raise ValueError("max_samples_per_phase must be a positive integer")
        if not isinstance(max_cycle_records, int) or max_cycle_records <= 0:
            raise ValueError("max_cycle_records must be a positive integer")
        self._max_samples = int(max_samples_per_phase)
        self._max_cycles = int(max_cycle_records)
        self._samples: dict[str, list[float]] = {}
        self._counts: dict[str, int] = {}
        self._totals: dict[str, float] = {}
        self._maxima: dict[str, float] = {}
        self._last: dict[str, float] = {}
        # §R 第 17 条（只读并列账）：同一条样本的 `time.process_time()` 差值。
        # 为什么必须有：墙钟秒无法分辨"这一段自己真的烧了 CPU"与"被别的线程
        # （后台生长/检查点序列化）抢走 GIL 把墙钟撑大"。CPU 秒与墙钟秒**并列**
        # 记录（同一个键、同一次 observe），使这两个来源可以用两个数直接分开。
        # 没有 CPU 样本的相位**不出现**这些键（默认路径的摘要形状逐位不变）。
        self._cpu_samples: dict[str, list[float]] = {}
        self._cpu_counts: dict[str, int] = {}
        self._cpu_totals: dict[str, float] = {}
        self._cpu_maxima: dict[str, float] = {}
        self._cycles: list[dict[str, Any]] = []
        self._cycles_seen = 0
        self._dropped_cycles = 0

    # ---------------------------------------------------------------- 记录

    def observe(self, name: str, seconds: float, *,
                cpu_seconds: float | None = None) -> float:
        """记一次相位耗时（秒）。返回值原样透传，方便 `x = observe(...)` 用法。

        非有限值或负值一律按 0.0 记（时钟异常不得让观测本身抛错），但**计数照记**
        ——"有一次观测但它不可用"与"没有观测"必须可区分。

        ``cpu_seconds``（§R 第 17 条，只读并列账）：同一次观测的
        `time.process_time()` 差值。`None`（缺省，也是今天所有既有调用点）⇒
        **不记任何 CPU 样本**，`phase()` 里连这些键都不出现 ⇒ 既有摘要逐位不变。
        """
        try:
            value = float(seconds)
        except (TypeError, ValueError):
            value = 0.0
        if not math.isfinite(value) or value < 0.0:
            value = 0.0
        key = str(name)
        samples = self._samples.get(key)
        if samples is None:
            samples = []
            self._samples[key] = samples
        samples.append(value)
        if len(samples) > self._max_samples:
            del samples[:len(samples) - self._max_samples // 2]
        self._counts[key] = self._counts.get(key, 0) + 1
        self._totals[key] = self._totals.get(key, 0.0) + value
        if value > self._maxima.get(key, 0.0):
            self._maxima[key] = value
        self._last[key] = value
        if cpu_seconds is not None:
            try:
                cpu_value = float(cpu_seconds)
            except (TypeError, ValueError):
                cpu_value = 0.0
            if not math.isfinite(cpu_value) or cpu_value < 0.0:
                cpu_value = 0.0
            cpu_samples = self._cpu_samples.get(key)
            if cpu_samples is None:
                cpu_samples = []
                self._cpu_samples[key] = cpu_samples
            cpu_samples.append(cpu_value)
            if len(cpu_samples) > self._max_samples:
                del cpu_samples[:len(cpu_samples) - self._max_samples // 2]
            self._cpu_counts[key] = self._cpu_counts.get(key, 0) + 1
            self._cpu_totals[key] = self._cpu_totals.get(key, 0.0) + cpu_value
            if cpu_value > self._cpu_maxima.get(key, 0.0):
                self._cpu_maxima[key] = cpu_value
        return value

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        """`with timing.timer("phase"): ...` —— 语义上就是 observe 一个差值。

        §R 第 17 条：同时并列记一个 `time.process_time()` 差值（只读，见
        `observe` 的 `cpu_seconds`）。
        """
        started = time.perf_counter()
        cpu_started = time.process_time()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - started,
                         cpu_seconds=time.process_time() - cpu_started)

    def record_cycle(self, record: Mapping[str, Any]) -> None:
        """记一条逐周期分相记录（有界；超出后丢弃最旧的一半，并如实计数）。"""
        self._cycles_seen += 1
        self._cycles.append(dict(record))
        if len(self._cycles) > self._max_cycles:
            dropped = len(self._cycles) - self._max_cycles // 2
            del self._cycles[:dropped]
            self._dropped_cycles += dropped

    def reset(self) -> None:
        self._samples.clear()
        self._counts.clear()
        self._totals.clear()
        self._maxima.clear()
        self._last.clear()
        self._cpu_samples.clear()
        self._cpu_counts.clear()
        self._cpu_totals.clear()
        self._cpu_maxima.clear()
        self._cycles.clear()
        self._cycles_seen = 0
        self._dropped_cycles = 0

    # ---------------------------------------------------------------- 读取

    def phase_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._samples))

    def phase(self, name: str) -> dict[str, Any]:
        """单相位的只读统计（没有观测时 count=0，其余为 None，**绝不**填 0 冒充）。"""
        samples = self._samples.get(str(name))
        if not samples:
            return {"count": 0, "total_seconds": None, "mean_seconds": None,
                    "max_seconds": None, "p50_seconds": None, "p90_seconds": None,
                    "last_seconds": None}
        record = {
            "count": len(samples),
            "total_seconds": float(self._totals.get(str(name), 0.0)),
            "mean_seconds": float(statistics.fmean(samples)),
            "max_seconds": float(self._maxima.get(str(name), 0.0)),
            "p50_seconds": _quantile(samples, 0.5),
            "p90_seconds": _quantile(samples, 0.9),
            "last_seconds": float(self._last.get(str(name), 0.0)),
        }
        key = str(name)
        cpu_samples = self._cpu_samples.get(key)
        if cpu_samples:
            # §R 第 17 条：只在**真的有** CPU 样本时出现（缺省路径逐位不变）。
            record["cpu_count"] = len(cpu_samples)
            record["cpu_total_seconds"] = float(self._cpu_totals.get(key, 0.0))
            record["cpu_mean_seconds"] = float(statistics.fmean(cpu_samples))
            record["cpu_max_seconds"] = float(self._cpu_maxima.get(key, 0.0))
            record["cpu_p50_seconds"] = _quantile(cpu_samples, 0.5)
            record["cpu_p90_seconds"] = _quantile(cpu_samples, 0.9)
        return record

    def cycle_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(record) for record in self._cycles)

    def summary(self, *, include_cycles: bool = True,
                phases: Sequence[str] | None = None) -> dict[str, Any]:
        """运行摘要里的只读视图。"""
        names = self.phase_names() if phases is None else tuple(str(n) for n in phases)
        document: dict[str, Any] = {
            "schema": PHASE_TIMING_SCHEMA,
            "read_only": True,
            "clock": "time.perf_counter",
            "statement": (
                "read-only phase timing: it never participates in selection, "
                "authorization, dispatch, growth or any gate; it only records "
                "where wall time went"),
            "phases": {name: self.phase(name) for name in names},
            "cycles_seen": int(self._cycles_seen),
            "cycles_dropped_from_records": int(self._dropped_cycles),
        }
        if include_cycles:
            document["cycles"] = [dict(record) for record in self._cycles]
        return document


class LockPhaseProbe:
    """把"等锁"与"持锁"的时长记进 `PhaseTiming` 的**透传**上下文管理器。

    **语义与真锁逐位相同**：进入时就是 `lock.acquire()`（同一个可重入锁对象，
    同线程重入行为不变），退出时就是 `lock.release()`；唯一多出来的是两次
    `perf_counter()`。它因此可以放在任何 `with lock:` 的位置上（例如交给后台
    生长线程与调度器检查点），而**不改变**任何互斥关系、超时或失败行为。

    **透传成员（§H2/S1 修复）**：`acquire()` / `release()` / `_is_owned()` 原样转发给
    底层锁。为什么必须有这三个：`growth._breathe()` 的判据是
    ``getattr(lock, "_is_owned", None)``，而"候选之间释放锁再取回"要靠它才成立。
    没有它们时（§C 之后到 §H2 之前）探针把那条让锁路径**静默关掉**了——探针本该
    "语义逐位相同"，这是一个由只读观测引入的行为回归。转发之后 `_breathe` 恢复
    原语义，且这三个转发**不记** wait/hold 样本（保持观测口径不变）。

    **`owned_phase`（只读，可选）**：真实的**持有累计**时长。`hold_phase` 记的是
    "从进到出的跨度"（里面可能夹着 `_breathe` 的让锁），`owned_phase` 记的是"锁真的
    被本线程持有的时间之和"，因此"整轮抱锁"与"分段持锁"可以用两个数直接分辨。
    """

    def __init__(self, lock: Any, timing: PhaseTiming, *,
                 wait_phase: str, hold_phase: str | None = None,
                 owned_phase: str | None = None,
                 release_phase: str | None = None) -> None:
        self._lock = lock
        self._timing = timing
        self._wait_phase = str(wait_phase)
        self._hold_phase = None if hold_phase is None else str(hold_phase)
        self._owned_phase = None if owned_phase is None else str(owned_phase)
        self._release_phase = None if release_phase is None else str(release_phase)
        self._entered_at = 0.0
        self._depth = 0
        self._owned_started_at: float | None = None
        self._owned_seconds = 0.0
        # "区段所有者"线程：只有**拥有外层 `with`** 的那个线程的取锁才重新开始
        # 计时。为什么需要：同一把图锁还会被别的线程（预检/检查点）短暂持有，
        # 而 `_breathe` 也会在那些线程里跑到；没有这条归属规则，别的线程的一次
        # 取锁会把计时起点留在"区段之外"，下一次结算就把**区段之间的空闲**也算
        # 进"持有"里（实测重复计入 ~2×）。归属规则使 `owned ≤ span` 成为结构性质。
        self._section_thread: int | None = None

    # ---------------------------------------------------- 透传（语义与真锁相同）
    def _is_owned(self) -> bool:
        """本线程是否持有底层锁（转发；底层不支持时如实返回 False）。"""
        probe = getattr(self._lock, "_is_owned", None)
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:  # noqa: BLE001 - 归属查询失败按"未持有"处理，绝不影响调用方
            return False

    def acquire(self, *args: Any, **kwargs: Any) -> Any:
        """转发 `acquire`（`_breathe` 的重新取锁）；**区段所有者**的取锁才起算。"""
        result = self._lock.acquire(*args, **kwargs)
        if self._owned_started_at is None                 and self._section_thread == threading.get_ident():
            self._owned_started_at = time.perf_counter()
        return result

    def release(self) -> Any:
        """转发 `release`（`_breathe` 的让锁）；结算这一段 owned 时长并按次计数。"""
        self._settle_owned()
        if self._release_phase is not None                 and self._section_thread == threading.get_ident():
            self._timing.observe(self._release_phase, 0.0)
        return self._lock.release()

    # ---------------------------------------------------- 观测
    def _settle_owned(self) -> None:
        if self._owned_started_at is None:
            return
        owner = self._section_thread
        self._owned_seconds += time.perf_counter() - self._owned_started_at
        self._owned_started_at = None
        del owner  # 仅用于可读性：结算与线程无关（锁就是被放开了）

    def __enter__(self) -> "LockPhaseProbe":
        started = time.perf_counter()
        self._lock.acquire()
        self._timing.observe(self._wait_phase, time.perf_counter() - started)
        self._entered_at = time.perf_counter()
        self._depth += 1
        if self._depth == 1:
            # 新的外层区段：记账从零开始（绝不把上一次的残留或别线程的起点带进来）。
            self._section_thread = threading.get_ident()
            self._owned_seconds = 0.0
            self._owned_started_at = self._entered_at
        elif self._owned_started_at is None:
            self._owned_started_at = self._entered_at
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._settle_owned()
        if self._hold_phase is not None:
            self._timing.observe(self._hold_phase,
                                 time.perf_counter() - self._entered_at)
        self._depth = max(0, self._depth - 1)
        if self._depth == 0:
            if self._owned_phase is not None:
                # 一次外层 `with` 一条 owned 样本（= 真的持有的累计），然后归零。
                self._timing.observe(self._owned_phase, self._owned_seconds)
            self._owned_seconds = 0.0
            self._owned_started_at = None
            self._section_thread = None
        self._lock.release()
        return False


__all__ = ["PHASE_TIMING_SCHEMA", "LockPhaseProbe", "PhaseTiming"]
