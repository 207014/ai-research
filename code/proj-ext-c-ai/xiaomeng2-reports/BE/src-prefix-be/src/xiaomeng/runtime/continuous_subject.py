"""Continuous scheduler for the complete XiaoMeng subject runtime.

This scheduler only supplies time, pause/resume, recovery, and checkpoint
discipline.  The callback it invokes must be the project's complete lifecycle
cycle; the scheduler never invents observations, actions, or learning data.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from threading import Condition, Event, RLock, Thread
from typing import Any, Callable, Mapping

from xiaomeng.learning.adaptive_core import AdaptiveCore
from xiaomeng.runtime.organs import OrganRegistry
from xiaomeng.runtime.subject_state import SubjectStateStore


class SubjectRunStatus(str, Enum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    DEGRADED = "DEGRADED"


@dataclass(frozen=True)
class SubjectClock:
    logical_tick: int = 0
    last_wall_time_ns: int = 0

    def advance(self) -> "SubjectClock":
        return SubjectClock(self.logical_tick + 1, time.time_ns())


@dataclass(frozen=True)
class SubjectRuntimeSnapshot:
    status: SubjectRunStatus
    logical_tick: int
    crash_count: int
    last_error: str | None
    restored_from: str
    checkpoint_revision: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "logical_tick": self.logical_tick,
            "crash_count": self.crash_count,
            "last_error": self.last_error,
            "restored_from": self.restored_from,
            "checkpoint_revision": self.checkpoint_revision,
        }


Cycle = Callable[[int], Any]
Recovery = Callable[[Exception, int], None]
CheckpointMetadata = Callable[[], Mapping[str, Any]]
CheckpointWriter = Callable[[AdaptiveCore, int, Mapping[str, Any]], None]


class ContinuousSubjectRuntime:
    """Run one persistent subject callback with durable clock and recovery."""

    def __init__(
        self,
        *,
        core: AdaptiveCore,
        registry: OrganRegistry,
        state_store: SubjectStateStore,
        cycle: Cycle,
        generation: int = 0,
        checkpoint_every: "int | Callable[[], int]" = 1,
        idle_seconds: float = 0.01,
        recovery: Recovery | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        checkpoint_lock: RLock | None = None,
        checkpoint_writer: CheckpointWriter | None = None,
    ) -> None:
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        # §C（2026-09-22）：`checkpoint_every` 允许是**声明函数**（每周期重新求值），
        # 使宿主可以声明"间隔由它自己实测的代价推导"（生产侧的
        # `_effective_checkpoint_interval()`）。int 契约逐位不变（默认 1 = 每个
        # 周期都落检查点）。声明函数返回值不合法时**失败闭合**（拒绝启动），
        # 绝不猜一个间隔。
        if callable(checkpoint_every):
            declared = checkpoint_every()
            if type(declared) is not int or declared < 1:
                raise ValueError(
                    "checkpoint_every declaration must return a positive integer")
        elif type(checkpoint_every) is not int or checkpoint_every < 1:
            raise ValueError("checkpoint_every must be positive")
        if idle_seconds < 0:
            raise ValueError("idle_seconds cannot be negative")
        self.core = core
        self.registry = registry
        self.state_store = state_store
        self.cycle = cycle
        self.generation = generation
        self.checkpoint_every = checkpoint_every
        self.idle_seconds = float(idle_seconds)
        self.recovery = recovery
        self.checkpoint_metadata = checkpoint_metadata
        self.checkpoint_lock = checkpoint_lock or RLock()
        # When a host installs a writer, it owns the single durable checkpoint
        # path (for example production's coalescing worker).  The scheduler then
        # never writes subject state directly, so two writers cannot interleave
        # on the same active checkpoint.
        self.checkpoint_writer = checkpoint_writer
        self.clock = SubjectClock()
        self._status = SubjectRunStatus.CREATED
        self._crash_count = 0
        self._last_error: str | None = None
        self._restored_from = "none"
        self._stop = Event()
        self._condition = Condition()
        self._thread: Thread | None = None
        self._checkpoint_revision = core.revision


    @classmethod
    def from_state(
        cls,
        *,
        registry: OrganRegistry,
        state_store: SubjectStateStore,
        cycle: Cycle,
        fallback_core: AdaptiveCore,
        generation: int = 0,
        prefer_fallback_core: bool = False,
        **kwargs: Any,
    ) -> "ContinuousSubjectRuntime":
        loaded = state_store.load()
        # A coordinator may already have restored the checkpoint and wired
        # dependent organs (precision, growth, topology) to that exact core.
        # In that case prefer the live fallback object to preserve one object
        # identity; standalone callers retain the historical load behavior.
        subject = cls(
            core=(fallback_core if prefer_fallback_core else (loaded.core or fallback_core)),
            registry=registry,
            state_store=state_store,
            cycle=cycle,
            generation=max(generation, loaded.generation),
            **kwargs,
        )
        subject._restored_from = loaded.restored_from
        registry_state = loaded.metadata.get("organ_registry")
        if isinstance(registry_state, Mapping):
            try:
                registry.restore_from_dict(registry_state)
            except (TypeError, ValueError, KeyError):
                # A malformed organ checkpoint must not stop recovery of the
                # subject core. Current process-local providers remain governed
                # by their live registry state.
                pass
        metadata = loaded.metadata.get("subject_runtime", {})
        if isinstance(metadata, Mapping):
            tick = metadata.get("logical_tick", 0)
            if type(tick) is int and tick >= 0:
                subject.clock = SubjectClock(tick, int(metadata.get("last_wall_time_ns", 0) or 0))
            crashes = metadata.get("crash_count", 0)
            if type(crashes) is int and crashes >= 0:
                subject._crash_count = crashes
            error = metadata.get("last_error")
            subject._last_error = None if error is None else str(error)
        subject._checkpoint_revision = subject.core.revision
        return subject

    @property
    def status(self) -> SubjectRunStatus:
        with self._condition:
            return self._status

    @property
    def running(self) -> bool:
        return self.status is SubjectRunStatus.RUNNING

    @property
    def snapshot(self) -> SubjectRuntimeSnapshot:
        with self._condition:
            return SubjectRuntimeSnapshot(
                self._status, self.clock.logical_tick, self._crash_count,
                self._last_error, self._restored_from, self._checkpoint_revision,
            )

    def start_background(self, *, max_cycles: int | None = None) -> Thread:
        with self._condition:
            if self._thread is not None and self._thread.is_alive():
                return self._thread
            if self._status is SubjectRunStatus.STOPPED:
                raise RuntimeError("subject runtime has been stopped")
            self._stop.clear()
            self._thread = Thread(target=self.run, kwargs={"max_cycles": max_cycles}, daemon=True, name="xiaomeng-subject")
            self._thread.start()
            return self._thread

    def run(self, *, max_cycles: int | None = None) -> SubjectRuntimeSnapshot:
        if max_cycles is not None and (type(max_cycles) is not int or max_cycles < 0):
            raise ValueError("max_cycles must be a non-negative integer or None")
        with self._condition:
            if self._status is SubjectRunStatus.STOPPED:
                raise RuntimeError("subject runtime has been stopped")
            self._status = SubjectRunStatus.RUNNING
            self._stop.clear()
            self._condition.notify_all()
        completed = 0
        try:
            while not self._stop.is_set() and (max_cycles is None or completed < max_cycles):
                with self._condition:
                    while self._status is SubjectRunStatus.PAUSED and not self._stop.is_set():
                        self._condition.wait(timeout=0.25)
                    if self._stop.is_set():
                        break
                    if self._status is SubjectRunStatus.STOPPED:
                        break
                    self.clock = self.clock.advance()
                    tick = self.clock.logical_tick
                try:
                    self.cycle(tick)
                    self._last_error = None
                except Exception as exc:
                    self._crash_count += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    with self._condition:
                        self._status = SubjectRunStatus.DEGRADED
                    if self.recovery is not None:
                        try:
                            self.recovery(exc, tick)
                        except Exception as recovery_exc:
                            self._last_error = f"{self._last_error}; recovery {type(recovery_exc).__name__}: {recovery_exc}"
                    # A failing cycle cannot create evidence, but the subject
                    # remains alive and can observe again after recovery.
                    with self._condition:
                        if self._status is SubjectRunStatus.DEGRADED and not self._stop.is_set():
                            self._status = SubjectRunStatus.RUNNING
                completed += 1
                if tick % self.declared_checkpoint_every() == 0:
                    self.checkpoint()
                if self.idle_seconds:
                    self._stop.wait(self.idle_seconds)
        finally:
            with self._condition:
                if self._status is not SubjectRunStatus.STOPPED:
                    self._status = SubjectRunStatus.STOPPED if self._stop.is_set() else SubjectRunStatus.CREATED
                self._condition.notify_all()
            self.checkpoint()
        return self.snapshot

    def declared_checkpoint_every(self) -> int:
        """本次 tick 生效的检查点间隔（声明函数每个周期重新求值）。

        int 契约下逐位等于修复前（返回值就是那个 int）；声明函数返回非法值时
        这里**失败闭合**（抛错而不是猜一个间隔）——活的循环绝不用一个未声明的
        间隔落检查点。
        """
        declared = self.checkpoint_every
        if callable(declared):
            declared = declared()
        if type(declared) is not int or declared < 1:
            raise ValueError(
                "checkpoint_every declaration must return a positive integer")
        return declared

    def pause(self) -> SubjectRuntimeSnapshot:
        with self._condition:
            if self._status is SubjectRunStatus.RUNNING:
                self._status = SubjectRunStatus.PAUSED
                self._condition.notify_all()
            return self.snapshot

    def resume(self) -> SubjectRuntimeSnapshot:
        with self._condition:
            if self._status in {SubjectRunStatus.PAUSED, SubjectRunStatus.DEGRADED, SubjectRunStatus.CREATED}:
                self._status = SubjectRunStatus.RUNNING
                self._stop.clear()
                self._condition.notify_all()
            return self.snapshot

    def stop(self) -> SubjectRuntimeSnapshot:
        self._stop.set()
        with self._condition:
            self._status = SubjectRunStatus.STOPPED
            self._condition.notify_all()
        self.checkpoint()
        return self.snapshot

    def request_stop(self) -> None:
        """Signal the loop to finish the current cycle and exit; do not join."""
        self._stop.set()
        with self._condition:
            self._condition.notify_all()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the loop thread to exit.  Returns False on timeout."""
        thread = self._thread
        if thread is None:
            return True
        if thread.is_alive():
            thread.join(timeout)
        return not thread.is_alive()

    def stop_and_join(self, *, timeout: float = 60.0) -> SubjectRuntimeSnapshot:
        """Stop, wait for the in-flight cycle to exit, then checkpoint.

        A caller that needs to close the ledger or body must use this instead of
        :meth:`stop`: the status is only set to STOPPED after the loop has
        actually left its cycle, so a timeout is reported as an error rather
        than a false STOPPED state.
        """
        self.request_stop()
        if not self.join(timeout):
            raise TimeoutError(
                "continuous subject loop did not exit within "
                f"{timeout:.1f}s; refusing to claim STOPPED or close the ledger")
        with self._condition:
            self._status = SubjectRunStatus.STOPPED
            self._condition.notify_all()
        self.checkpoint()
        return self.snapshot

    def checkpoint(self) -> None:
        with self.checkpoint_lock:
            # LifecycleCoordinator owns the complete subject metadata.  Merge
            # the scheduler's clock into that snapshot so a periodic runtime
            # checkpoint cannot erase language, precision, growth, ledger, or
            # memory metadata.
            supplied = self.checkpoint_metadata() if self.checkpoint_metadata is not None else {}
            if not isinstance(supplied, Mapping):
                raise TypeError("checkpoint_metadata must return a mapping")
            metadata = dict(supplied)
            metadata["subject_runtime"] = {
                **(dict(metadata.get("subject_runtime", {}))
                   if isinstance(metadata.get("subject_runtime", {}), Mapping) else {}),
                "logical_tick": self.clock.logical_tick,
                "last_wall_time_ns": self.clock.last_wall_time_ns,
                "crash_count": self._crash_count,
                "last_error": self._last_error,
            }
            if self.checkpoint_writer is not None:
                # The host owns the one durable writer; do not touch the store
                # here or two writers could race the same checkpoint.
                self.checkpoint_writer(self.core, self.generation, metadata)
            else:
                # The organ registry remains mandatory even when no lifecycle
                # supplier is installed (the standalone scheduler contract).
                metadata["organ_registry"] = self.registry.to_dict()
                self.state_store.save_active(
                    self.core, generation=self.generation, metadata=metadata)
            self._checkpoint_revision = self.core.revision



__all__ = ["SubjectRunStatus", "SubjectClock", "SubjectRuntimeSnapshot", "ContinuousSubjectRuntime"]
