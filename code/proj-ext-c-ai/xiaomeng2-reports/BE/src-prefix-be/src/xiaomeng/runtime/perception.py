"""通用感觉与动作时序契约（主体层）。

**为什么需要这个模块（T23 / G5）**

主体核心必须能运行在**任何**环境上。要做到这一点，主体层不能 `import`
任何具体环境的模块，也不能认识具体环境的枚举、规则或分数含义。它只需要
三样东西：

1. **观察**：连续帧样本 + 由它导出的运动估计（`FrameSampleView` /
   `MotionEstimateView`）。这些量是纯几何与像素统计，与"这是什么游戏"无关。
2. **时序**：动作生命周期与控制器接口（`ActionLifecycleManagerView` /
   `ControllerView`）。主体只关心"当前有没有一个在飞的动作"以及"下一帧
   该请谁做决定"，不关心动作在环境里意味着什么。
3. **观察器**：把一条"取帧"回调变成独立采样线程的实现（`FrameObserver`）。
   它属于**通用数字身体**（感觉器官），不属于环境语义。

本模块只声明**结构**（Protocol）与一个诚实的"未挂载"统计量，不含任何环境
标识、设备名或环境规则。

**实现从哪来**：具体实现由环境适配器在导入时登记（见
`register_frame_observer_provider`）。主体层通过 `default_frame_observer_factory()`
按需取得唯一的通用实现，绝不按环境名硬编码。若没有任何实现可用，调用方必须
失败闭合（不伪造帧）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

__all__ = [
    "ActionLifecycleManagerView",
    "ActionLifecycleView",
    "ControllerDecisionView",
    "ControllerView",
    "FrameObserver",
    "FrameObserverFactory",
    "FrameSampleView",
    "MotionEstimateView",
    "NeutralObserverStats",
    "ObserverStatsView",
    "default_frame_observer_factory",
    "frame_observer_providers",
    "register_frame_observer_provider",
    "reset_frame_observer_providers",
    "status_value",
]


def status_value(status: Any) -> str:
    """把一个状态量规范成字符串。

    环境侧的状态量可能是 `str`、`str`-Enum（`value` 属性）或其它带 `value`
    的对象。主体层只需要一个可比较、可持久化的规范串，因此统一走这里，而不是
    在主体里 `import` 任何环境枚举。
    """
    value = getattr(status, "value", status)
    return value if isinstance(value, str) else str(value)


@runtime_checkable
class FrameSampleView(Protocol):
    """一帧真实采集画面的通用视图（结构型契约，不绑定任何实现）。"""

    frame_id: str
    mono_ns: int
    pixels: Any
    visual_ref: str
    capture_latency_ns: int


@runtime_checkable
class MotionEstimateView(Protocol):
    """仅由连续帧像素推出的运动估计（通用几何量）。"""

    frame_id: str
    previous_frame_id: str | None
    changed_fraction: float
    centroid_px: tuple[float, float] | None
    displacement_px: tuple[float, float] | None
    velocity_px_per_s: tuple[float, float] | None
    trajectory_px: tuple[tuple[float, float], ...]
    confidence: float
    source_frame_ids: tuple[str, ...]
    status: Any


@runtime_checkable
class ObserverStatsView(Protocol):
    """观察器的实测统计（含"未挂载"的诚实值）。"""

    target_hz: float
    actual_hz: float
    frame_count: int
    dropped_frames: int
    last_error: str | None

    def to_dict(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class NeutralObserverStats:
    """没有挂载任何视觉源时的统计：零帧 + 明确原因，绝不伪造帧。"""

    target_hz: float
    actual_hz: float = 0.0
    frame_count: int = 0
    dropped_frames: int = 0
    last_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_hz": self.target_hz,
            "actual_hz": self.actual_hz,
            "frame_count": self.frame_count,
            "dropped_frames": self.dropped_frames,
            "last_error": self.last_error,
        }


@runtime_checkable
class FrameObserver(Protocol):
    """独立采样并分析真实帧的观察器（感觉器官）。"""

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def latest(self) -> Any: ...

    def recent(self, *args: Any, **kwargs: Any) -> Any: ...

    def stats(self) -> ObserverStatsView: ...


FrameObserverFactory = Callable[..., FrameObserver]


@runtime_checkable
class ActionLifecycleView(Protocol):
    """一个在飞动作的通用视图。"""

    action_id: str
    requested_action: str
    last_observed_mono_ns: int
    status: Any
    decision_reason: str


@runtime_checkable
class ActionLifecycleManagerView(Protocol):
    """动作生命周期的通用管理器视图。"""

    @property
    def current(self) -> ActionLifecycleView | None: ...

    def begin(self, requested_action: str, reason: str) -> ActionLifecycleView: ...

    def observe(self, mono_ns: int | None = None) -> ActionLifecycleView | None: ...

    def change(self, requested_action: str, reason: str) -> ActionLifecycleView: ...

    def release(self) -> ActionLifecycleView | None: ...


@runtime_checkable
class ControllerDecisionView(Protocol):
    """一次"感知 → 决定"的通用结果。"""

    requested_action: str | None
    confidence: float
    reason: str
    executed: bool
    lifecycle: Any


@runtime_checkable
class ControllerView(Protocol):
    """把连续感知交给策略函数的通用控制器视图。"""

    def on_perception(
        self,
        estimate: MotionEstimateView,
        history: Sequence[MotionEstimateView],
    ) -> ControllerDecisionView: ...


# --------------------------------------------------------------------------
# 通用观察器实现的登记点
#
# 实现文件当前位于环境适配器目录下（属**放置债**，见 T23 文档的残留清单）。
# 主体层只按"提供者 id"取用，从不按环境名 import；登记内容是实现，不是环境语义。
# --------------------------------------------------------------------------
_OBSERVER_PROVIDERS: dict[str, FrameObserverFactory] = {}


def register_frame_observer_provider(provider_id: str, factory: FrameObserverFactory) -> None:
    """登记一个通用连续观察器实现（幂等；同一 id 不允许静默覆盖）。"""
    if not isinstance(provider_id, str) or not provider_id.strip():
        raise ValueError("observer provider id must be a non-empty string")
    if not callable(factory):
        raise TypeError("observer factory must be callable")
    existing = _OBSERVER_PROVIDERS.get(provider_id)
    if existing is not None and existing is not factory:
        raise RuntimeError(
            f"observer provider {provider_id!r} is already registered by a different factory")
    _OBSERVER_PROVIDERS[provider_id] = factory


def frame_observer_providers() -> tuple[str, ...]:
    return tuple(sorted(_OBSERVER_PROVIDERS))


def reset_frame_observer_providers() -> None:
    """仅供测试隔离使用：清空登记表。"""
    _OBSERVER_PROVIDERS.clear()


def default_frame_observer_factory() -> FrameObserverFactory:
    """返回唯一的通用观察器实现；零个或多个都失败闭合。

    先尝试按需发现环境适配器（它们会登记自己的通用实现），因此调用方不需要
    知道任何环境名，也不需要预先 import 任何环境模块。
    """
    if not _OBSERVER_PROVIDERS:
        from xiaomeng.runtime.environment_registry import discover_environment_adapters

        discover_environment_adapters()
    if len(_OBSERVER_PROVIDERS) == 1:
        return next(iter(_OBSERVER_PROVIDERS.values()))
    if not _OBSERVER_PROVIDERS:
        raise RuntimeError(
            "no frame observer implementation is available: no environment adapter "
            "registered a continuous observation provider, and no synthetic frame "
            "will be fabricated")
    raise RuntimeError(
        "ambiguous frame observer implementation: "
        f"{sorted(_OBSERVER_PROVIDERS)} are registered")
